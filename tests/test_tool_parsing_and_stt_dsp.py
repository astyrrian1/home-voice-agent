from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import httpx

from home_voice_agent.aec import AecCaptureFrame
from home_voice_agent.barge_in import FullDuplexBargeInController
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import (
    detect_verbal_notification_claim,
    extract_inline_tool_calls,
    normalize_and_pad_stt_pcm16_16k,
    parse_structured_tool_outcomes,
)
from home_voice_agent.prompts import build_system_prompt
from home_voice_agent.settings import Settings
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


def test_gemma4_curly_brace_tool_syntax_malformed_args_and_verbal_hallucination_guard() -> None:
    # 1. Gemma 4 native single-pipe + curly-brace inline tool syntax must strip cleanly & parse notification
    gemma4_raw = (
        "Let me alert them. "
        '<|tool_call>call:notify_occupants{announcement:<|"|>Visitor waiting out front.<|"|>,'
        'purpose:<|"|>Package inquiry<|"|>,visitor_name:<|"|>Alex<|"|>}<tool_call|>'
    )
    stripped, notif, end_req = extract_inline_tool_calls(gemma4_raw)
    assert stripped == "Let me alert them."
    assert "<|" not in stripped
    assert "|>" not in stripped
    assert notif is not None
    assert notif.visitor_name == "Alex"
    assert notif.purpose == "Package inquiry"
    assert notif.announcement == "Visitor waiting out front."
    assert end_req is False

    # 2. Structured tool_calls with omitted purpose or non-JSON Gemma args must not silently drop
    struct_notif, _ = parse_structured_tool_outcomes(
        {
            0: {
                "name": "notify_occupants",
                "arguments": '{"announcement": "Someone is at the door."}',
            }
        },
        fallback_purpose="Visitor asking for assistance",
    )
    assert struct_notif is not None
    assert struct_notif.purpose == "Someone is at the door."

    malformed_notif, _ = parse_structured_tool_outcomes(
        {
            0: {
                "name": "notify_occupants",
                "arguments": '{purpose:<|"|>Urgent delivery<|"|>,announcement:<|"|>Delivery at door.<|"|>}',
            }
        }
    )
    assert malformed_notif is not None
    assert malformed_notif.purpose == "Urgent delivery"

    # 3. Verbal notification claim detector catches hallucinated claims but ignores questions/conditions
    assert (
        detect_verbal_notification_claim(
            "I am notifying the occupants that you are here to discuss a matter. Please wait a moment."
        )
        is True
    )
    assert (
        detect_verbal_notification_claim(
            "I have notified the occupants of your arrival. Is there anything else?"
        )
        is True
    )
    assert (
        detect_verbal_notification_claim(
            "Please tell me why you are here so I can notify the occupants."
        )
        is False
    )


def test_prefill_includes_concierge_tools_and_verbal_hallucination_synthesizes_safe_alert() -> None:
    seen_payloads: list[dict[str, object]] = []
    notified_callbacks: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "SCENE: visitor on porch"}}]},
                )
            # Simulate Turn 9 bug: Gemma emits attached event at 4ms, then verbally claims it is
            # notifying occupants WITHOUT emitting delta.tool_calls!
            sse = (
                b'event: attached\ndata: {"session":"sess-kv","position":412}\n\n'
                b'data: {"choices":[{"delta":{"content":"I am notifying the occupants right away. Please wait a moment."}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x08\x00" * 1920)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-kv")
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=b"\xff\xd8\xff\xd9")

        # Single-call multimodal X-Loom-Session prefill MUST pass tools=CONCIERGE_TOOLS
        assert len(seen_payloads) == 1
        assert "tools" in seen_payloads[0]
        assert seen_payloads[0]["tools"]

        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            on_notification=lambda n: notified_callbacks.append(n.announcement),
            override_visitor_text="I am here to test an unusual phrase.",
        )
        assert res.notification is not None
        # Safe indoor spoken announcement (never raw untrusted visitor text), while purpose captures transcript
        assert "visitor" in res.notification.announcement.lower()
        assert "unusual phrase" in res.notification.purpose
        assert len(notified_callbacks) == 1
        await engine.aclose()

    asyncio.run(_run())


def test_stt_normalization_padding_preroll_retention_and_prompt_structure() -> None:
    # 1. System prompt preserves newlines and keeps open-ended house manager identity
    ctx = LoomSessionContext(session_id="sess-p")
    rendered = build_system_prompt(ctx)
    assert "\n" in rendered
    assert "house manager" in rendered.lower()

    # 2. Quiet far-field 16kHz turn PCM is gently boosted and padded with 160ms (5120B) leading/trailing silence
    quiet_tone = struct.pack("<800h", *([1800, -1800] * 400))  # 50ms @ peak 1800
    padded = normalize_and_pad_stt_pcm16_16k(quiet_tone)
    assert len(padded) == len(quiet_tone) + 5120 * 2
    assert padded[:5120] == b"\x00" * 5120
    assert padded[-5120:] == b"\x00" * 5120
    mid_samples = [s for (s,) in struct.iter_unpack("<h", padded[5120:-5120])]
    assert max(abs(s) for s in mid_samples) > 4500

    # 3. Back-to-back utterances retain trailing silence as pre-roll instead of opening with 0ms pre-roll
    def _mk_frame(pcm: bytes, rms: int, *, voice: bool) -> AecCaptureFrame:
        return AecCaptureFrame(
            pcm16_16k=pcm,
            engine="native_webrtc_apm",
            reference_ready=True,
            capture_rms=rms,
            output_rms=rms,
            capture_peak=rms,
            output_peak=rms,
            residual_echo_ratio=0.0,
            erle_db=20.0,
            residual_echo_likelihood=0.0,
            voice_detected=voice,
            suppressed=not voice,
        )

    import math

    ctrl = FullDuplexBargeInController()
    speech_40ms = struct.pack(
        "<640h",
        *(round(5000 * math.sin(2.0 * math.pi * 700.0 * idx / 16000.0)) for idx in range(640)),
    )
    sil_40ms = b"\x00" * 1280
    for _ in range(4):
        assert ctrl.process_frame(_mk_frame(speech_40ms, 4000, voice=True)) is None
    committed = None
    for _ in range(13):
        committed = ctrl.process_frame(_mk_frame(sil_40ms, 20, voice=False))
        if committed is not None:
            break
    assert committed is not None
    # Immediately after commit, pre-roll ring buffer MUST already hold >=280ms of trailing silence!
    assert ctrl._pre_roll_total_ms >= 280

    # 4. Wakeup dither overlaps inside vocoder hold window instead of adding +120ms on top
    async def _check_overlap() -> None:
        q = DoorbellSpeakerQueue(
            session_id="overlap-1",
            keepalive_silence=True,
            initial_silence_preroll_seconds=0.0,
            burst_preroll_frames=6,
            jitter_buffer_frames=33,
            wait_for_talk_ready=False,
            pace_realtime=True,
        )
        q.set_generation_hold_hint(generation_id=1, buffer_frames=33, hold_seconds=0.30)
        emitted: list[bytes] = []

        async def _prod() -> None:
            await asyncio.sleep(1.05)  # accumulate >=50 silent frames
            q.enqueue_pcm24k(b"\x30\x10" * 480 * 10, generation_id=1)  # 10 frames (<33)
            await asyncio.sleep(0.42)
            q.close()

        pt = asyncio.create_task(_prod())
        async for chunk in q.iter_pcm24k_frames():
            emitted.append(chunk)
        await pt
        # First speech frame must have already started draining by ~1.05 + 0.30s = ~1.35s (not 1.35 + 0.12 = 1.47s)
        assert any(c[:2] == b"\x30\x10" for c in emitted)

    asyncio.run(_check_overlap())


def test_notify_occupants_synthesizes_clean_announcement_when_omitted() -> None:
    """Omitting optional announcement saves tool-call tokens while still producing a natural indoor alert."""
    from home_voice_agent.loom_text import parse_structured_tool_outcomes

    notif, end_req = parse_structured_tool_outcomes(
        {
            0: {
                "id": "call_1",
                "name": "notify_occupants",
                "arguments": json.dumps(
                    {
                        "visitor_name": "Alex",
                        "affiliation": "FedEx",
                        "purpose": "Package requiring a signature",
                    }
                ),
            }
        }
    )
    assert end_req is False
    assert notif is not None
    assert (
        notif.announcement == "Alex with FedEx is at the front door: Package requiring a signature."
    )

    notif_aff_only, _ = parse_structured_tool_outcomes(
        {
            0: {
                "id": "call_2",
                "name": "notify_occupants",
                "arguments": json.dumps({"affiliation": "UPS", "purpose": "Delivering a parcel."}),
            }
        }
    )
    assert notif_aff_only is not None
    assert (
        notif_aff_only.announcement == "Someone from UPS is at the front door: Delivering a parcel."
    )
