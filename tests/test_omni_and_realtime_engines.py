from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest

from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import OccupantNotification
from home_voice_agent.main import create_app
from home_voice_agent.metrics import AgentMetrics
from home_voice_agent.omni_engine import (
    LoomOmniEngine,
    OmniAudioStreamDecoder,
    OmniTranscriptDeduplicator,
    adapt_omni_system_prompt,
    build_omni_empty_reply_fallback,
    decode_audio_delta_pcm24k,
    strip_omni_role_prefix,
)
from home_voice_agent.prompts import load_prompt_catalog
from home_voice_agent.realtime_engine import (
    HARU_FRAME_HZ,
    HARU_FRAME_SAMPLES_24K,
    HARU_PCM_SAMPLE_RATE,
    LoomRealtimeDuplexEngine,
    SidecarClassification,
    build_audio_input_frame,
    build_barge_in_frame,
    build_session_start_frame,
    build_sidecar_classifier_messages,
    classify_sidecar_utterance,
    parse_realtime_server_message,
    parse_sidecar_classification,
)
from home_voice_agent.settings import DEFAULT_LOCK_PATH, Settings


def test_decode_audio_delta_pcm24k_handles_valid_empty_and_malformed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_pcm = b"\x01\x02\x03\x04"
    encoded = base64.b64encode(raw_pcm).decode("ascii")
    assert decode_audio_delta_pcm24k({"audio": {"data": encoded}}) == raw_pcm
    assert decode_audio_delta_pcm24k({}) == b""
    assert decode_audio_delta_pcm24k({"audio": {"data": ""}}) == b""
    assert decode_audio_delta_pcm24k({"audio": {"data": "   "}}) == b""
    assert decode_audio_delta_pcm24k({"audio": "not-a-dict"}) == b""
    # validate=True must reject embedded non-base64 characters rather than silently stripping them.
    with caplog.at_level("WARNING", logger="home_voice_agent.omni_engine"):
        assert decode_audio_delta_pcm24k({"audio": {"data": "AA!A"}}) == b""
        assert decode_audio_delta_pcm24k({"audio": {"data": "AA AA"}}) == b""
        assert decode_audio_delta_pcm24k({"audio": {"data": "not-valid-base64!!!"}}) == b""
    assert any("malformed base64" in rec.message for rec in caplog.records)


def test_omni_audio_stream_decoder_odd_byte_carry_and_eof() -> None:
    # Two chunks split on an odd byte join cleanly at EOF.
    dec = OmniAudioStreamDecoder()
    assert dec.feed_delta({"audio": {"data": base64.b64encode(b"\x01\x02\x03").decode()}}) == (
        b"\x01\x02"
    )
    # Malformed chunk in between must not clobber the carried byte.
    assert dec.feed_delta({"audio": {"data": "AA!A"}}) == b""
    assert dec.feed_delta({"audio": {"data": base64.b64encode(b"\x04\x05\x06").decode()}}) == (
        b"\x03\x04\x05\x06"
    )
    dec.finish()

    # Dangling odd byte at EOF raises exact ValueError message.
    bad = OmniAudioStreamDecoder()
    assert bad.feed_delta({"audio": {"data": base64.b64encode(b"\x0a\x0b\x0c").decode()}}) == (
        b"\x0a\x0b"
    )
    with pytest.raises(ValueError, match=r"^truncated odd-byte PCM16 stream$"):
        bad.finish()


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        # content-only
        ([{"content": "Hello "}, {"content": "world."}], "Hello world."),
        # transcript-only
        (
            [
                {"audio": {"transcript": "Hello "}},
                {"audio": {"transcript": "world."}},
            ],
            "Hello world.",
        ),
        # content-then-transcript (chunked + summary)
        (
            [
                {"content": "Hello "},
                {"content": "world."},
                {"audio": {"transcript": "Hello world."}},
            ],
            "Hello world.",
        ),
        # transcript-then-content
        (
            [
                {"audio": {"transcript": "Hello world."}},
                {"content": "Hello "},
                {"content": "world."},
            ],
            "Hello world.",
        ),
        # both in same delta
        (
            [{"content": "Same text.", "audio": {"transcript": "Same text."}}],
            "Same text.",
        ),
        # whitespace-only content must not lock out transcript
        (
            [{"content": "   "}, {"audio": {"transcript": "Spoken."}}, {"content": "Spoken."}],
            "Spoken.",
        ),
        # interior whitespace preserved once channel is locked
        (
            [{"content": "Hi"}, {"content": " "}, {"content": "there"}],
            "Hi there",
        ),
    ],
)
def test_omni_transcript_deduplicator_all_orderings(
    deltas: list[dict[str, Any]],
    expected: str,
) -> None:
    dedup = OmniTranscriptDeduplicator()
    out = "".join(dedup.feed_delta(d) for d in deltas)
    assert out == expected
    assert dedup.text() == expected


def test_loom_omni_engine_hybrid_vs_native_modes() -> None:
    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    metrics = AgentMetrics(passive_mode=True)

    hybrid_cfg = Settings(
        passive_mode=True,
        stack_profile="loom-qwen3-omni-hybrid",
    )
    hybrid = LoomOmniEngine(settings=hybrid_cfg, lock=lock, metrics=metrics)
    assert hybrid.native_audio_output_enabled is False
    assert hybrid.needs_vocoder_cushion is True
    assert hybrid.llm_model_id == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    assert hybrid.build_omni_chat_extras() == {}
    assert hybrid._extra_llm_body() == {}
    hybrid.bind_verified_models({"models": {"omni": "Qwen/Qwen3-Omni-30B-A3B-Instruct-Q4"}})
    assert hybrid.llm_model_id == "Qwen/Qwen3-Omni-30B-A3B-Instruct-Q4"

    native_cfg = Settings(
        passive_mode=True,
        stack_profile="loom-qwen3-omni-native",
    )
    assert native_cfg.loom_omni_url == "http://127.0.0.1:13305"
    assert native_cfg.loom_omni_model == "qwen3-omni-thinker"
    assert native_cfg.loom_omni_voice == "chelsie"
    assert native_cfg.loom_omni_tap_mode == "optional"
    native = LoomOmniEngine(settings=native_cfg, lock=lock, metrics=metrics)
    assert native.native_audio_output_enabled is True
    assert native.needs_vocoder_cushion is False
    assert native.llm_model_id == "qwen3-omni-thinker"
    assert native.omni_voice == "chelsie"
    assert native.tap_mode == "optional"
    assert native.suppress_on_tool_call is True
    expected_extras = {
        "modalities": ["text", "audio"],
        "audio": {
            "format": "pcm16",
            "sample_rate": 24000,
            "voice": "chelsie",
            "suppress_on_tool_call": True,
            "tap_mode": "optional",
        },
    }
    assert native.build_omni_chat_extras() == expected_extras
    assert native._extra_llm_body() == expected_extras
    followup = native.build_omni_followup_extras(already_notified=True)
    assert "next_action" in followup
    assert "Do NOT call any further tools." in followup["next_action"]
    assert native.build_omni_followup_extras(already_notified=False) == {}
    end_only_followup = native.build_omni_followup_extras(
        already_notified=False, fn_name="end_session", end_requested=True
    )
    assert "next_action" in end_only_followup
    assert "Do NOT call any further tools." in end_only_followup["next_action"]

    base_prompt = load_prompt_catalog(settings=native_cfg).system_prompt_template
    adapted = native.build_omni_system_prompt(base_prompt)
    assert adapted == adapt_omni_system_prompt(base_prompt)
    assert "Spoken-first ordering:" not in adapted
    assert "Tool-call ordering:" in adapted
    assert "Never only promise in text to notify the household" in adapted
    assert "My name is Alex" in adapted or "name-only" in adapted.lower()
    assert "ambient non-speech" in adapted.lower()
    assert "signature" in adapted.lower()
    assert "end_session" in adapted
    assert "trusted_environment_context" in adapted
    assert "Assistant:" in adapted

    # _build_system_prompt uses the Omni adapter while base engine keeps base prompt intact.
    base_engine = LoomConversationEngine(settings=hybrid_cfg, lock=lock, metrics=metrics)
    ctx = LoomSessionContext(session_id="prompt-test", door_state="closed")
    assert "Spoken-first ordering:" in base_engine._build_system_prompt(ctx)
    assert "Tool-call ordering:" in native._build_system_prompt(ctx)


def test_loom_omni_hooks_vs_base_engine_contract() -> None:
    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    metrics = AgentMetrics(passive_mode=True)
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-hybrid")
    catalog = load_prompt_catalog(settings=cfg)

    base = LoomConversationEngine(settings=cfg, lock=lock, metrics=metrics)
    omni = LoomOmniEngine(settings=cfg, lock=lock, metrics=metrics)
    calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "notify_occupants", "arguments": "{}"},
        }
    ]

    # Base keeps content=None and omits Strategy-B next_action.
    assert base._build_step2_assistant_message(step1_preamble="", tool_calls=calls) == {
        "role": "assistant",
        "content": None,
        "tool_calls": calls,
    }
    base_end_payload = base._build_tool_result_payload(
        "end_session", end_requested=True, was_already_notified=False, catalog=catalog
    )
    assert base_end_payload == {"ok": True, "status": "ending_session"}
    assert "next_action" not in base._build_tool_result_payload(
        "notify_occupants", end_requested=False, was_already_notified=False, catalog=catalog
    )

    # Omni passes content="" (never None) and attaches next_action on ALL Turn-2 tool responses.
    assert omni._build_step2_assistant_message(step1_preamble="", tool_calls=calls) == {
        "role": "assistant",
        "content": "",
        "tool_calls": calls,
    }
    assert omni._build_step2_assistant_message(step1_preamble="Got it.", tool_calls=calls) == {
        "role": "assistant",
        "content": "Got it.",
        "tool_calls": calls,
    }
    notify_wait = omni._build_tool_result_payload(
        "notify_occupants", end_requested=False, was_already_notified=False, catalog=catalog
    )
    assert notify_wait["mode"] == "post_notify"
    assert "next_action" in notify_wait
    assert "Do NOT call any further tools." in notify_wait["next_action"]

    notify_close = omni._build_tool_result_payload(
        "notify_occupants", end_requested=True, was_already_notified=False, catalog=catalog
    )
    assert notify_close["mode"] == "closing_after_notify"
    assert "next_action" in notify_close
    assert "Do NOT call any further tools." in notify_close["next_action"]

    end_only = omni._build_tool_result_payload(
        "end_session", end_requested=True, was_already_notified=False, catalog=catalog
    )
    assert end_only["status"] == "ending_session"
    assert "next_action" in end_only
    assert "Do NOT call any further tools." in end_only["next_action"]


def test_strip_omni_role_prefix_and_fallbacks() -> None:
    assert (
        strip_omni_role_prefix("Assistant: Thank you, have a great day!")
        == "Thank you, have a great day!"
    )
    assert strip_omni_role_prefix("assistant: Hello there!") == "Hello there!"
    assert strip_omni_role_prefix("<|im_start|>assistant\nWelcome!") == "Welcome!"
    assert strip_omni_role_prefix("User: hi") == "hi"
    assert strip_omni_role_prefix("Hello there!") == "Hello there!"
    assert strip_omni_role_prefix("User manual is on the table.") == "User manual is on the table."

    notif = OccupantNotification(
        visitor_name="Alex",
        affiliation="FedEx",
        purpose="signature required",
        announcement="Alex from FedEx needs a signature.",
    )
    drop_en = build_omni_empty_reply_fallback(
        visitor_transcript="Amazon delivery, left a box.",
        notification=notif,
        end_requested=True,
    )
    assert "leave it" in drop_en.lower()
    assert "wait" not in drop_en.lower()

    drop_es = build_omni_empty_reply_fallback(
        visitor_transcript="Hola, traigo un paquete de Amazon.",
        notification=notif,
        end_requested=True,
    )
    assert "puerta" in drop_es.lower()
    assert "gracias" in drop_es.lower()

    sig_en = build_omni_empty_reply_fallback(
        visitor_transcript="This is Alex with FedEx, I need a signature.",
        notification=notif,
        end_requested=False,
    )
    assert "let the household know" in sig_en.lower()

    urgent_notif = OccupantNotification(
        visitor_name="",
        affiliation="",
        purpose="emergency water pipe burst",
        announcement="Water pipe burst near driveway.",
    )
    urgent_en = build_omni_empty_reply_fallback(
        visitor_transcript="A water pipe near your driveway burst!",
        notification=urgent_notif,
        end_requested=False,
    )
    assert "alerted" in urgent_en.lower()

    solicitor_en = build_omni_empty_reply_fallback(
        visitor_transcript="We are offering free solar estimates.",
        notification=None,
        end_requested=True,
    )
    assert "not interested" in solicitor_en.lower()

    assert (
        build_omni_empty_reply_fallback(
            visitor_transcript="Hi there.",
            notification=None,
            end_requested=False,
        )
        == ""
    )


def _sse_bytes(events: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


@pytest.mark.parametrize(
    ("step2_content", "transcript", "expected_reply_substr", "expect_warning"),
    [
        (
            "Assistant: Got it, thank you—someone will be right out.",
            "This is Alex with FedEx, I need a signature.",
            "Got it, thank you",
            False,
        ),
        (
            "",
            "This is Alex with FedEx, I need a signature.",
            "let the household know",
            True,
        ),
        (
            "",
            "Hola, traigo un paquete de Amazon.",
            "puerta",
            True,
        ),
    ],
)
def test_loom_omni_run_visitor_turn_model_id_step2_and_fallback(
    caplog: pytest.LogCaptureFixture,
    step2_content: str,
    transcript: str,
    expected_reply_substr: str,
    expect_warning: bool,
) -> None:
    captured_requests: list[dict[str, Any]] = []
    is_drop = "paquete" in transcript

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            if len(captured_requests) == 1:
                tool_deltas: list[dict[str, Any]] = [
                    {
                        "index": 0,
                        "id": "call_notify",
                        "function": {
                            "name": "notify_occupants",
                            "arguments": json.dumps({"purpose": "delivery"}),
                        },
                    }
                ]
                if is_drop:
                    tool_deltas.append(
                        {
                            "index": 1,
                            "id": "call_end",
                            "function": {"name": "end_session", "arguments": "{}"},
                        }
                    )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes(
                        [
                            {"choices": [{"delta": {"tool_calls": tool_deltas}}]},
                        ]
                    ),
                )
            events: list[dict[str, Any]] = []
            if step2_content:
                events.append({"choices": [{"delta": {"content": step2_content}}]})
            else:
                events.append({"choices": [{"delta": {}}]})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(events),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x01\x00" * 400)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    metrics = AgentMetrics(passive_mode=True)
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-hybrid")
    engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=metrics,
        http_transport=httpx.MockTransport(handler),
    )
    engine.bind_verified_models({"models": {"omni": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}})

    ctx = LoomSessionContext(session_id="omni-turn-test", door_state="closed")
    pcm_chunks: list[bytes] = []
    notifications: list[OccupantNotification] = []

    with caplog.at_level("WARNING", logger="home_voice_agent.omni_engine"):
        result = asyncio.run(
            engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda chunk, _gen: pcm_chunks.append(chunk),
                on_notification=notifications.append,
                override_visitor_text=transcript,
            )
        )

    assert len(captured_requests) == 2
    for req in captured_requests:
        assert req["model"] == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
        assert "chat_template_kwargs" not in req

    step1_sys = captured_requests[0]["messages"][0]["content"]
    assert "Tool-call ordering:" in step1_sys

    step2_msgs = captured_requests[1]["messages"]
    assistant_tool_msg = next(m for m in step2_msgs if m.get("tool_calls"))
    assert assistant_tool_msg["content"] == ""
    tool_msgs = [m for m in step2_msgs if m.get("role") == "tool"]
    assert tool_msgs
    for tm in tool_msgs:
        payload = json.loads(tm["content"])
        assert "next_action" in payload
        assert "Do NOT call any further tools." in payload["next_action"]

    assert len(notifications) == 1
    assert result.end_session_requested is is_drop
    assert expected_reply_substr.lower() in result.assistant_reply.lower()
    assert not result.assistant_reply.lower().startswith("assistant:")
    assert pcm_chunks
    has_fallback_warn = any("empty post-tool reply" in rec.message for rec in caplog.records)
    assert has_fallback_warn is expect_warning


def test_sidecar_classifier_messages_and_parser_canonical_cases() -> None:
    msgs = build_sidecar_classifier_messages(
        "This is Alex with FedEx. I need a signature for a parcel.",
        visual_summary="Person holding a cardboard box",
        door_state="closed",
    )
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "notify" in msgs[0]["content"]
    assert "end_session" in msgs[0]["content"]
    assert "signature" in msgs[0]["content"].lower()
    assert "solicitor" in msgs[0]["content"].lower()
    assert "ambient" in msgs[0]["content"].lower()
    assert "Person holding a cardboard box" in msgs[1]["content"]
    assert "Alex with FedEx" in msgs[1]["content"]

    canonical_samples = [
        (
            '{"notify": true, "end_session": true, "visitor_name": "", "affiliation": "", "purpose": "package delivery", "summary": "Visitor: package delivery"}',
            True,
            True,
        ),
        (
            '```json\n{"notify": true, "end_session": true, "visitor_name": "", "affiliation": "Amazon", "purpose": "package drop-off", "summary": "Amazon: package drop-off"}\n```',
            True,
            True,
        ),
        (
            '<think>routine ups</think>{"notify": true, "end_session": true, "visitor_name": "", "affiliation": "UPS", "purpose": "package drop-off", "summary": "UPS: package drop-off"}',
            True,
            True,
        ),
        (
            'Sure! {"notify": true, "end_session": false, "visitor_name": "Alex", "affiliation": "FedEx", "purpose": "signature required", "summary": "Alex / FedEx: signature required"}',
            True,
            False,
        ),
        (
            '{"notify": true, "end_session": false, "visitor_name": "", "affiliation": "", "purpose": "signature required", "summary": "Visitor: signature required"}',
            True,
            False,
        ),
        (
            '{"notify": true, "end_session": false, "visitor_name": "", "affiliation": "", "purpose": "burst water pipe", "summary": "Urgent: burst water pipe near driveway"}',
            True,
            False,
        ),
        (
            '{"notify": false, "end_session": true, "visitor_name": "", "affiliation": "Solar Co", "purpose": "unsolicited solar sales", "summary": ""}',
            False,
            True,
        ),
        (
            '{"notify": true, "end_session": true, "visitor_name": "", "affiliation": "Amazon", "purpose": "package delivery", "summary": "Amazon: package delivery"}',
            True,
            True,
        ),
        (
            '{"notify": false, "end_session": false, "visitor_name": "", "affiliation": "", "purpose": "greeting", "summary": ""}',
            False,
            False,
        ),
        (
            '{"notify": false, "end_session": false, "visitor_name": "", "affiliation": "", "purpose": "ambient noise", "summary": ""}',
            False,
            False,
        ),
    ]
    assert len(canonical_samples) == 10
    for raw, exp_notify, exp_end in canonical_samples:
        parsed = parse_sidecar_classification(raw)
        assert isinstance(parsed, SidecarClassification)
        assert parsed.notify is exp_notify
        assert parsed.end_session is exp_end

    # String "false" must NEVER coerce to True.
    str_false = parse_sidecar_classification('{"notify": "false", "end_session": "false"}')
    assert str_false.notify is False
    assert str_false.end_session is False

    # Missing summary on notify=True synthesizes fallback summary.
    auto_sum = parse_sidecar_classification(
        '{"notify": true, "end_session": true, "visitor_name": "Sam", "affiliation": "UPS", "purpose": "", "summary": ""}',
        fallback_purpose="package drop-off",
    )
    assert auto_sum.purpose == "package drop-off"
    assert auto_sum.summary == "Sam / UPS: package drop-off"

    # Malformed / empty / non-dict fail safe to (False, False).
    for bad in ("", "   ", "not json", "[]", '"string"', "{broken"):
        res = parse_sidecar_classification(bad)
        assert res.notify is False
        assert res.end_session is False


def test_classify_sidecar_utterance_sends_zero_temp_no_think_and_fails_safe() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "notify": True,
                                    "end_session": True,
                                    "visitor_name": "",
                                    "affiliation": "Amazon",
                                    "purpose": "package drop-off",
                                    "summary": "Amazon: package drop-off",
                                }
                            )
                        }
                    }
                ]
            },
        )

    async def _run() -> tuple[SidecarClassification, SidecarClassification, SidecarClassification]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
            ok = await classify_sidecar_utterance(
                client=client,
                base_url="http://127.0.0.1:13305",
                model="google/gemma-4-E4B-it",
                transcript="Amazon delivery, left it by the door.",
            )
            empty = await classify_sidecar_utterance(
                client=client,
                base_url="http://127.0.0.1:13305",
                model="google/gemma-4-E4B-it",
                transcript="   ",
            )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="unavailable"))
        ) as err_client:
            err = await classify_sidecar_utterance(
                client=err_client,
                base_url="http://127.0.0.1:13305",
                model="google/gemma-4-E4B-it",
                transcript="Got a package.",
            )
        return ok, empty, err

    ok, empty, err = asyncio.run(_run())
    assert len(seen_bodies) == 1
    assert seen_bodies[0]["temperature"] == 0.0
    assert seen_bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen_bodies[0]["stream"] is False
    assert ok.notify is True
    assert ok.end_session is True
    assert ok.affiliation == "Amazon"
    assert empty.notify is False
    assert empty.end_session is False
    assert err.notify is False
    assert err.end_session is False


def test_realtime_frame_builders_and_parser() -> None:
    assert HARU_FRAME_HZ == 7.5
    assert HARU_PCM_SAMPLE_RATE == 24000
    assert HARU_FRAME_SAMPLES_24K == 3200

    start = build_session_start_frame(model="haru-4b-rt", prompt_tokens=[248076, 248076])
    assert start == {
        "type": "session.start",
        "model": "haru-4b-rt",
        "prompt_tokens": [248076, 248076],
    }

    inp = build_audio_input_frame(b"\x00\x01\x02\x03")
    assert inp["type"] == "input_audio_buffer.append"
    assert base64.b64decode(inp["audio"]) == b"\x00\x01\x02\x03"

    assert build_barge_in_frame() == {"type": "session.barge_in"}

    reply_pcm = b"\x10\x20\x30\x40"
    ev = parse_realtime_server_message(
        json.dumps(
            {
                "type": "response.audio.delta",
                "audio": base64.b64encode(reply_pcm).decode("ascii"),
                "token_id": 248076,
                "pad": True,
            }
        )
    )
    assert ev.event_type == "response.audio.delta"
    assert ev.pcm24k == reply_pcm
    assert ev.token_id == 248076
    assert ev.pad is True
    assert ev.interrupted is False

    intr = parse_realtime_server_message(b'{"type":"turn.interrupted","pad":true}')
    assert intr.interrupted is True
    assert intr.pad is True
    assert intr.pcm24k == b""


class _FakeWebSocket:
    def __init__(self, replies: list[str]) -> None:
        self.sent: list[dict[str, Any]] = []
        self._replies = list(replies)

    async def __aenter__(self) -> _FakeWebSocket:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def send(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def recv(self) -> str:
        return self._replies.pop(0)


def test_realtime_stream_exchange_handles_barge_in_and_cancellation() -> None:
    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    metrics = AgentMetrics(passive_mode=True)
    cfg = Settings(passive_mode=True, stack_profile="loom-haru4b-duplex")
    engine = LoomRealtimeDuplexEngine(settings=cfg, lock=lock, metrics=metrics)
    assert engine.needs_vocoder_cushion is False
    assert engine.sidecar_enabled is True
    engine.bind_verified_models({"models": {"realtime": "haru-4b-v2"}})
    assert engine.realtime_model == "haru-4b-v2"

    pcm_out = b"\x05\x06\x07\x08"
    reply_msg = json.dumps(
        {"type": "audio.frame", "audio": base64.b64encode(pcm_out).decode("ascii")}
    )
    fake_ws = _FakeWebSocket([reply_msg, reply_msg])
    received: list[tuple[bytes, int]] = []
    calls = 0

    def _is_cancelled() -> bool:
        nonlocal calls
        calls += 1
        # Cancel before second frame is sent
        return calls >= 3

    async def _run() -> tuple[int, float]:
        return await engine.stream_realtime_exchange(
            pcm24k_frames=[b"\x00" * 64, b"\x01" * 64],
            generation_id=7,
            is_cancelled=_is_cancelled,
            on_tts_pcm24k=lambda chunk, gen_id: received.append((chunk, gen_id)),
            prompt_tokens=[1, 2],
            barge_in=True,
            ws_connect=lambda *_a, **_kw: fake_ws,
        )

    emitted, first_audio_ms = asyncio.run(_run())
    assert emitted == 1
    assert first_audio_ms >= 0.0
    assert received == [(pcm_out, 7)]
    assert fake_ws.sent[0] == {
        "type": "session.start",
        "model": "haru-4b-v2",
        "prompt_tokens": [1, 2],
    }
    assert fake_ws.sent[1] == {"type": "session.barge_in"}
    assert fake_ws.sent[2]["type"] == "input_audio_buffer.append"
    assert fake_ws.sent[3] == {"type": "session.barge_in"}


def test_omni_engine_build_system_prompt_is_idempotent() -> None:
    from home_voice_agent.loom_engine import LoomSessionContext

    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    metrics = AgentMetrics(passive_mode=True)
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-hybrid")
    engine = LoomOmniEngine(settings=cfg, lock=lock, metrics=metrics)
    prompt = engine._build_system_prompt(LoomSessionContext(session_id="s-omni-idem"))
    assert prompt.count("QWEN3-OMNI GUARDRAILS:") == 1


def test_omni_strip_unclosed_think_block() -> None:
    assert strip_omni_role_prefix("Hello <think>internal reasoning") == "Hello"
    assert strip_omni_role_prefix("<think>never closed") == ""
    assert strip_omni_role_prefix("Assistant: <think>ok</think>Got it.") == "Got it."
    assert strip_omni_role_prefix("Assistant: Hi <think attr='1'>secret") == "Hi"


def test_sidecar_unclosed_think_and_non_dict_choice_fail_safe() -> None:
    parsed = parse_sidecar_classification('<think>{"notify": true, "end_session": true}')
    assert parsed.notify is False
    assert parsed.end_session is False

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": ["not-a-dict"]})

    async def _run() -> SidecarClassification:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await classify_sidecar_utterance(
                client=client,
                base_url="http://127.0.0.1:13321",
                model="test-model",
                transcript="Hello there",
            )

    res = asyncio.run(_run())
    assert res.notify is False
    assert res.end_session is False


@pytest.mark.parametrize("tap_mode", ["off", "optional", "required"])
def test_loom_omni_native_tap_modes_headers_and_strategy_b_turn2(
    tap_mode: str,
) -> None:
    captured_requests: list[tuple[dict[str, Any], dict[str, str]]] = []
    tts_calls: list[dict[str, Any]] = []
    native_pcm = b"\x01\x02\x03\x04\x05\x06"
    native_b64 = base64.b64encode(native_pcm).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            hdrs = {k.lower(): v for k, v in request.headers.items()}
            captured_requests.append((body, hdrs))
            if len(captured_requests) == 1:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_notify",
                                                    "function": {
                                                        "name": "notify_occupants",
                                                        "arguments": '{"purpose":"delivery"}',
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
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "audio": {
                                            "data": native_b64,
                                            "transcript": "I have let the household know.",
                                        }
                                    }
                                }
                            ]
                        }
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            tts_calls.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x99\x00" * 100)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    metrics = AgentMetrics(passive_mode=True)
    cfg = Settings(
        passive_mode=True,
        stack_profile="loom-qwen3-omni-native",
        loom_omni_voice="ethan",
        loom_omni_tap_mode=tap_mode,  # type: ignore[arg-type]
        loom_omni_suppress_on_tool_call=True,
    )
    engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=metrics,
        http_transport=httpx.MockTransport(handler),
    )
    ctx = LoomSessionContext(
        session_id="omni-native-sess",
        door_state="closed",
        loom_checkpoint="ckpt-abc",
    )
    pcm_chunks: list[bytes] = []
    result = asyncio.run(
        engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda chunk, _gen: pcm_chunks.append(chunk),
            override_visitor_text="Package delivery at the front door.",
        )
    )

    assert len(captured_requests) == 2
    for req_body, req_hdrs in captured_requests:
        assert req_body["model"] == "qwen3-omni-thinker"
        assert req_body["modalities"] == ["text", "audio"]
        assert req_body["audio"] == {
            "format": "pcm16",
            "sample_rate": 24000,
            "voice": "ethan",
            "suppress_on_tool_call": True,
            "tap_mode": tap_mode,
        }
        if tap_mode == "off":
            assert req_hdrs.get("x-loom-session") == "omni-native-sess"
            assert req_hdrs.get("x-loom-checkpoint") == "ckpt-abc"
        else:
            assert "x-loom-session" not in req_hdrs
            assert "x-loom-checkpoint" not in req_hdrs

    assert tts_calls == []
    assert b"".join(pcm_chunks) == native_pcm
    assert result.assistant_reply == "I have let the household know."


@pytest.mark.parametrize(
    ("events", "expected_reply"),
    [
        # content-only
        (
            [
                {"choices": [{"delta": {"content": "Hello there. "}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "How can I help?",
                                "audio": {"data": base64.b64encode(b"\x01\x02\x03\x04").decode()},
                            }
                        }
                    ]
                },
            ],
            "Hello there. How can I help?",
        ),
        # transcript-only
        (
            [
                {"choices": [{"delta": {"audio": {"transcript": "Hello there. "}}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "audio": {
                                    "transcript": "How can I help?",
                                    "data": base64.b64encode(b"\x01\x02\x03\x04").decode(),
                                }
                            }
                        }
                    ]
                },
            ],
            "Hello there. How can I help?",
        ),
        # content-then-transcript
        (
            [
                {"choices": [{"delta": {"content": "Hello there. How can I help?"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "audio": {
                                    "transcript": "Hello there. How can I help?",
                                    "data": base64.b64encode(b"\x01\x02\x03\x04").decode(),
                                }
                            }
                        }
                    ]
                },
            ],
            "Hello there. How can I help?",
        ),
        # transcript-then-content
        (
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "audio": {
                                    "transcript": "Hello there. How can I help?",
                                    "data": base64.b64encode(b"\x01\x02\x03\x04").decode(),
                                }
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {"content": "Hello there. How can I help?"}}]},
            ],
            "Hello there. How can I help?",
        ),
    ],
)
def test_loom_omni_native_sse_dedup_orderings_and_live_tts_suppression(
    events: list[dict[str, Any]],
    expected_reply: str,
) -> None:
    tts_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(events),
            )
        if request.url.path == "/v1/audio/speech":
            tts_calls.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x00\x00" * 50)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-native")
    engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(handler),
    )
    pcm_chunks: list[bytes] = []
    result = asyncio.run(
        engine.run_visitor_turn(
            ctx=LoomSessionContext(session_id="dedup-test", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda chunk, _gen: pcm_chunks.append(chunk),
            override_visitor_text="Hi there.",
        )
    )
    assert result.assistant_reply == expected_reply
    assert b"".join(pcm_chunks) == b"\x01\x02\x03\x04"
    assert tts_calls == []


def test_loom_omni_native_odd_byte_carry_and_eof_error() -> None:
    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-native")

    # Split 4-byte PCM across odd chunks (3 bytes + 1 byte) -> succeeds cleanly.
    def split_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": "Hi.",
                                        "audio": {
                                            "data": base64.b64encode(b"\x10\x20\x30").decode()
                                        },
                                    }
                                }
                            ]
                        },
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "audio": {"data": base64.b64encode(b"\x40").decode()},
                                    }
                                }
                            ]
                        },
                    ]
                ),
            )
        raise AssertionError(f"Unexpected TTS call: {request.url}")

    ok_engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(split_handler),
    )
    chunks: list[bytes] = []
    res = asyncio.run(
        ok_engine.run_visitor_turn(
            ctx=LoomSessionContext(session_id="odd-ok", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: chunks.append(c),
            override_visitor_text="Hello",
        )
    )
    assert res.assistant_reply == "Hi."
    assert chunks == [b"\x10\x20", b"\x30\x40"]

    # Truncated odd-byte PCM at EOF raises ValueError("truncated odd-byte PCM16 stream").
    def trunc_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": "Hi.",
                                        "audio": {
                                            "data": base64.b64encode(b"\x10\x20\x30").decode()
                                        },
                                    }
                                }
                            ]
                        }
                    ]
                ),
            )
        raise AssertionError(f"Unexpected TTS call: {request.url}")

    bad_engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(trunc_handler),
    )
    with pytest.raises(ValueError, match=r"^truncated odd-byte PCM16 stream$"):
        asyncio.run(
            bad_engine.run_visitor_turn(
                ctx=LoomSessionContext(session_id="odd-bad", door_state="closed"),
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Hello",
            )
        )


def test_loom_omni_native_post_eof_external_tts_fallback_rules() -> None:
    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-native")

    # 1. Text-only, no native audio, no tool calls -> single post-EOF external TTS call.
    tts_inputs: list[str] = []

    def text_only_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {"choices": [{"delta": {"content": "Hello there! "}}]},
                        {"choices": [{"delta": {"content": "How can I help you today?"}}]},
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content.decode("utf-8"))
            tts_inputs.append(body["input"])
            return httpx.Response(200, content=b"\x05\x00" * 80)
        raise AssertionError(f"Unexpected URL: {request.url}")

    engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(text_only_handler),
    )
    pcm: list[bytes] = []
    res = asyncio.run(
        engine.run_visitor_turn(
            ctx=LoomSessionContext(session_id="fb-text-only", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: pcm.append(c),
            override_visitor_text="Hi there",
        )
    )
    assert res.assistant_reply == "Hello there! How can I help you today?"
    assert tts_inputs == ["Hello there! How can I help you today?"]
    assert pcm

    # 2. Step 1 has text + tool call (no audio) -> NO external TTS on Step 1;
    #    Step 2 has text-only (no audio, no tools) -> ONE external TTS call for Step 2 only.
    step_calls = 0
    step_tts_inputs: list[str] = []

    def tool_then_text_handler(request: httpx.Request) -> httpx.Response:
        nonlocal step_calls
        if request.url.path == "/v1/chat/completions":
            step_calls += 1
            if step_calls == 1:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "content": "One moment. ",
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_1",
                                                    "function": {
                                                        "name": "notify_occupants",
                                                        "arguments": '{"purpose":"delivery"}',
                                                    },
                                                }
                                            ],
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
                content=_sse_bytes(
                    [{"choices": [{"delta": {"content": "I have let the household know."}}]}]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content.decode("utf-8"))
            step_tts_inputs.append(body["input"])
            return httpx.Response(200, content=b"\x07\x00" * 80)
        raise AssertionError(f"Unexpected URL: {request.url}")

    engine2 = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(tool_then_text_handler),
    )
    asyncio.run(
        engine2.run_visitor_turn(
            ctx=LoomSessionContext(session_id="fb-step2", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Delivery for you",
        )
    )
    assert step_calls == 2
    assert step_tts_inputs == ["I have let the household know."]

    # 3. Greeting turn with native audio suppresses external TTS; text-only falls back post-EOF.
    greeting_tts: list[str] = []

    def greeting_native_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": "Welcome! ",
                                        "audio": {
                                            "data": base64.b64encode(b"\x01\x02\x03\x04").decode()
                                        },
                                    }
                                }
                            ]
                        },
                        {"choices": [{"delta": {"content": "How can I help?"}}]},
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            greeting_tts.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x02\x00" * 40)
        raise AssertionError(f"Unexpected URL: {request.url}")

    gr_engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(greeting_native_handler),
    )
    gr_pcm: list[bytes] = []
    gr_res = asyncio.run(
        gr_engine.run_live_vision_greeting(
            ctx=LoomSessionContext(session_id="fb-greet", door_state="closed"),
            snapshot_jpeg=None,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: gr_pcm.append(c),
        )
    )
    assert gr_res.assistant_reply == "Welcome! How can I help?"
    assert greeting_tts == []
    assert b"".join(gr_pcm) == b"\x01\x02\x03\x04"

    # 4. Sanitized-empty (think-only) text with no audio and no tools -> NO external TTS.
    empty_tts: list[str] = []

    def think_only_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "<think>hmm</think>"}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            empty_tts.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x02\x00" * 40)
        raise AssertionError(f"Unexpected URL: {request.url}")

    empty_engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(think_only_handler),
    )
    asyncio.run(
        empty_engine.run_visitor_turn(
            ctx=LoomSessionContext(session_id="fb-empty", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Hi",
        )
    )
    assert empty_tts == []


@pytest.mark.parametrize(
    (
        "audio_output",
        "tap_mode",
        "status_coupled",
        "models_coupled",
        "speech_up",
        "expected_http",
        "expected_fallback_ready",
        "expected_source",
    ),
    [
        # /v1/status preferred over /v1/models; fallback speech up
        (
            True,
            "required",
            {"speech_ready": True, "tap_ready": True, "ready": True, "voices": ["chelsie"]},
            {"speech_ready": False, "tap_ready": False, "ready": False},
            True,
            200,
            True,
            "status",
        ),
        # tap_mode=required succeeds even if external fallback speech is down
        (
            True,
            "required",
            {"speech_ready": True, "tap_ready": True, "ready": True},
            None,
            False,
            200,
            False,
            "status",
        ),
        # /v1/status missing -> falls back to /v1/models coupled_audio
        (
            True,
            "required",
            None,
            {"speech_ready": True, "tap_ready": True, "ready": True, "voices": [{"name": "ethan"}]},
            True,
            200,
            True,
            "models",
        ),
        # tap_mode=required fails closed when tap_ready=False
        (
            True,
            "required",
            {"speech_ready": True, "tap_ready": False, "ready": False},
            None,
            True,
            503,
            None,
            None,
        ),
        # tap_mode=required fails closed when coupled_audio missing
        (True, "required", None, None, True, 503, None, None),
        # tap_mode=optional passes when speech_ready=True even if tap_ready=False
        (
            True,
            "optional",
            {"speech_ready": True, "tap_ready": False, "ready": False},
            None,
            False,
            200,
            False,
            "status",
        ),
        # tap_mode=optional passes via fallback when speech_ready=False and speech_base UP
        (
            True,
            "optional",
            {"speech_ready": False, "tap_ready": False, "ready": False},
            None,
            True,
            200,
            True,
            "status",
        ),
        # tap_mode=optional fails closed when both speech_ready=False and speech_base DOWN
        (
            True,
            "optional",
            {"speech_ready": False, "tap_ready": False, "ready": False},
            None,
            False,
            503,
            None,
            None,
        ),
        # tap_mode=off passes when speech_ready=True
        (
            True,
            "off",
            {"speech_ready": True, "tap_ready": False, "ready": False},
            None,
            True,
            200,
            True,
            "status",
        ),
        # hybrid mode still requires speech_base/v1/models
        (False, "optional", None, None, False, 503, None, None),
        (False, "optional", None, None, True, 200, True, None),
    ],
)
def test_readyz_probes_coupled_audio_and_fallback_speech(
    audio_output: bool,
    tap_mode: str,
    status_coupled: dict[str, Any] | None,
    models_coupled: dict[str, Any] | None,
    speech_up: bool,
    expected_http: int,
    expected_fallback_ready: bool | None,
    expected_source: str | None,
) -> None:
    import sys
    from pathlib import Path

    dev_worker = Path(__file__).resolve().parents[1] / "scripts" / "dev_aec_worker.py"
    seen_paths: list[tuple[int | None, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append((request.url.port, request.url.path))
        if request.url.port == 13305 and request.url.path == "/v1/models":
            entry: dict[str, Any] = {"id": "qwen3-omni-thinker"}
            if models_coupled is not None:
                entry["loom"] = {"coupled_audio": models_coupled}
            return httpx.Response(200, json={"object": "list", "data": [entry]})
        if request.url.port == 13305 and request.url.path == "/v1/status":
            if status_coupled is None:
                return httpx.Response(404, text="not found")
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "id": "qwen3-omni-thinker",
                            "loom": {"coupled_audio": status_coupled},
                        }
                    ]
                },
            )
        if request.url.port == 13320 and request.url.path == "/v1/models":
            if not speech_up:
                return httpx.Response(503, text="speech down")
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"id": "Qwen/Qwen3-TTS-12Hz-1.7B"}],
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    async def _run() -> None:
        cfg = Settings(
            passive_mode=True,
            inference_backend="loom_omni",
            loom_omni_url="http://127.0.0.1:13305",
            loom_speech_url="http://127.0.0.1:13320",
            loom_omni_model="qwen3-omni-thinker",
            loom_omni_audio_output_enabled=audio_output,
            loom_omni_tap_mode=tap_mode,  # type: ignore[arg-type]
            aec_worker_command=f"{sys.executable} {dev_worker} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
            aec_require_native_engine=True,
        )
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(handler))
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.get("/readyz")
                assert resp.status_code == expected_http
                assert (13305, "/v1/models") in seen_paths
                if audio_output:
                    assert (13305, "/v1/status") in seen_paths
                else:
                    assert (13305, "/v1/status") not in seen_paths
                assert (13320, "/v1/models") in seen_paths
                if expected_http == 200:
                    body = resp.json()["loom_omni"]
                    assert body["tap_mode"] == tap_mode
                    assert body["fallback_speech_ready"] is expected_fallback_ready
                    if expected_source is not None:
                        assert body["coupled_audio"]["source"] == expected_source
                        assert body["coupled_audio"]["speech_ready"] is bool(
                            (status_coupled or models_coupled or {}).get("speech_ready")
                        )
                        assert body["coupled_audio"]["tap_ready"] is bool(
                            (status_coupled or models_coupled or {}).get("tap_ready")
                        )
                    else:
                        assert "coupled_audio" not in body
        finally:
            await app.state.aec_pool.close()

    asyncio.run(_run())


def test_p1_step1_tool_call_with_reply_falls_back_when_step2_skipped() -> None:
    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    cfg = Settings(
        passive_mode=True,
        stack_profile="loom-qwen3-omni-native",
        loom_omni_suppress_on_tool_call=True,
    )
    closing_reply = "Thank you so much! Please feel free to leave the package by the door."

    # (a) run_visitor_turn: notify_occupants + end_session + >28-char reply, zero native audio
    chat_calls = 0
    tts_inputs: list[str] = []

    def visitor_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls
        if request.url.path == "/v1/chat/completions":
            chat_calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": closing_reply,
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_notify",
                                                "function": {
                                                    "name": "notify_occupants",
                                                    "arguments": '{"purpose":"package drop-off"}',
                                                },
                                            },
                                            {
                                                "index": 1,
                                                "id": "call_end",
                                                "function": {
                                                    "name": "end_session",
                                                    "arguments": "{}",
                                                },
                                            },
                                        ],
                                    }
                                }
                            ]
                        }
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            tts_inputs.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x03\x00" * 80)
        raise AssertionError(f"Unexpected URL: {request.url}")

    engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(visitor_handler),
    )
    pcm: list[bytes] = []
    notifs: list[OccupantNotification] = []
    res = asyncio.run(
        engine.run_visitor_turn(
            ctx=LoomSessionContext(session_id="p1-visitor", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: pcm.append(c),
            on_notification=notifs.append,
            override_visitor_text="Amazon delivery, leaving it at the door.",
        )
    )
    assert chat_calls == 1
    assert res.end_session_requested is True
    assert len(notifs) == 1
    assert res.assistant_reply == closing_reply
    assert tts_inputs == [closing_reply]
    assert pcm

    # (b) run_agent_event: notify_occupants + end_session + reply, zero native audio
    ev_chat_calls = 0
    ev_tts_inputs: list[str] = []

    def event_handler(request: httpx.Request) -> httpx.Response:
        nonlocal ev_chat_calls
        if request.url.path == "/v1/chat/completions":
            ev_chat_calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": closing_reply,
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_n",
                                                "function": {
                                                    "name": "notify_occupants",
                                                    "arguments": '{"purpose":"delivery"}',
                                                },
                                            },
                                            {
                                                "index": 1,
                                                "id": "call_e",
                                                "function": {
                                                    "name": "end_session",
                                                    "arguments": "{}",
                                                },
                                            },
                                        ],
                                    }
                                }
                            ]
                        }
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            ev_tts_inputs.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x04\x00" * 80)
        raise AssertionError(f"Unexpected URL: {request.url}")

    ev_engine = LoomOmniEngine(
        settings=cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(event_handler),
    )
    ev_pcm: list[bytes] = []
    ev_notifs: list[OccupantNotification] = []
    ev_res = asyncio.run(
        ev_engine.run_agent_event(
            ctx=LoomSessionContext(session_id="p1-event", door_state="closed"),
            event_text="Visitor left package and walked away.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: ev_pcm.append(c),
            on_notification=ev_notifs.append,
            allow_tools=True,
        )
    )
    assert ev_chat_calls == 1
    assert ev_res.end_session_requested is True
    assert len(ev_notifs) == 1
    assert ev_tts_inputs == [closing_reply]
    assert ev_pcm


def test_utility_and_prefill_calls_omit_audio_extras_in_native_mode() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Hello there, how can I help you at the front door?"
                            }
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-native")
    engine = LoomOmniEngine(
        settings=cfg,
        lock=load_loom_lock(DEFAULT_LOCK_PATH),
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(handler),
    )
    ctx = LoomSessionContext(session_id="util-text", door_state="closed")

    async def _run() -> None:
        await engine.generate_styled_announcement(directive="Please wait a moment.")
        await engine.generate_greeting_text(environment_context="Afternoon, sunny.")
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=None)
        await engine._describe_snapshot_jpeg(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01")
        # Force warmup_prefix_cache down the POST path too so we prove it omits audio extras.
        warmup_cfg = cfg.model_copy(update={"inference_backend": "loom"})
        orig_settings = engine.settings
        engine.settings = warmup_cfg
        try:
            assert await engine.warmup_prefix_cache(system_prompt="You are a concierge.") is True
        finally:
            engine.settings = orig_settings

    asyncio.run(_run())
    assert len(seen_bodies) == 5
    for body in seen_bodies:
        assert body["stream"] is False
        assert "modalities" not in body
        assert "audio" not in body
        assert "chat_template_kwargs" not in body


def test_native_edge_cases_greeting_fallback_cancel_dedup_hybrid_headers_and_agent_event() -> None:
    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    native_cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-native")

    # 1. run_live_vision_greeting text-only post-EOF fallback
    gr_tts: list[str] = []

    def gr_text_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {"choices": [{"delta": {"content": "Hi there! "}}]},
                        {"choices": [{"delta": {"content": "How can I help today?"}}]},
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            gr_tts.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x01\x00" * 40)
        raise AssertionError(f"Unexpected URL: {request.url}")

    gr_eng = LoomOmniEngine(
        settings=native_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(gr_text_handler),
    )
    gr_res = asyncio.run(
        gr_eng.run_live_vision_greeting(
            ctx=LoomSessionContext(session_id="gr-fb", door_state="closed"),
            snapshot_jpeg=None,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
    )
    assert gr_res.assistant_reply == "Hi there! How can I help today?"
    assert gr_tts == ["Hi there! How can I help today?"]

    # 2. audio_decoder.finish() skipped on abort/cancel with dangling odd byte
    cancelled_after_first = False
    cancel_flag = False

    def odd_abort_handler(request: httpx.Request) -> httpx.Response:
        nonlocal cancelled_after_first
        cancelled_after_first = True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "Hi.",
                                    "audio": {"data": base64.b64encode(b"\x01\x02\x03").decode()},
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {"content": " More."}}]},
                ]
            ),
        )

    abort_eng = LoomOmniEngine(
        settings=native_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(odd_abort_handler),
    )
    abort_pcm: list[bytes] = []

    def _on_abort_pcm(chunk: bytes, _gen: int) -> None:
        nonlocal cancel_flag
        abort_pcm.append(chunk)
        cancel_flag = True

    abort_res = asyncio.run(
        abort_eng.run_visitor_turn(
            ctx=LoomSessionContext(session_id="odd-cancel", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: cancel_flag,
            on_tts_pcm24k=_on_abort_pcm,
            override_visitor_text="Hello",
        )
    )
    assert cancelled_after_first is True
    assert cancel_flag is True
    assert abort_res.cancelled is True
    assert b"".join(abort_pcm) == b"\x01\x02"

    # 3. OmniTranscriptDeduplicator resets across 2 sequential turns
    turn_idx = 0

    def two_turn_handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_idx
        turn_idx += 1
        b64 = base64.b64encode(b"\x01\x02\x03\x04").decode()
        evs: list[dict[str, Any]]
        if turn_idx == 1:
            evs = [
                {"choices": [{"delta": {"content": "Turn one."}}]},
                {"choices": [{"delta": {"audio": {"transcript": "Turn one.", "data": b64}}}]},
            ]
        else:
            evs = [
                {"choices": [{"delta": {"audio": {"transcript": "Turn two.", "data": b64}}}]},
                {"choices": [{"delta": {"content": "Turn two."}}]},
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes(evs),
        )

    two_eng = LoomOmniEngine(
        settings=native_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(two_turn_handler),
    )
    two_ctx = LoomSessionContext(session_id="two-turns", door_state="closed")
    r1 = asyncio.run(
        two_eng.run_visitor_turn(
            ctx=two_ctx,
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="First",
        )
    )
    r2 = asyncio.run(
        two_eng.run_visitor_turn(
            ctx=two_ctx,
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Second",
        )
    )
    assert r1.assistant_reply == "Turn one."
    assert r2.assistant_reply == "Turn two."

    # 4. Hybrid mode preserves X-Loom-Session/X-Loom-Checkpoint even with tap_mode="required"
    hyb_hdrs: list[dict[str, str]] = []

    def hybrid_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            hyb_hdrs.append({k.lower(): v for k, v in request.headers.items()})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Hybrid reply."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x01\x00" * 40)
        raise AssertionError(f"Unexpected URL: {request.url}")

    hyb_cfg = Settings(
        passive_mode=True,
        stack_profile="loom-qwen3-omni-hybrid",
        loom_omni_tap_mode="required",
    )
    hyb_eng = LoomOmniEngine(
        settings=hyb_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(hybrid_handler),
    )
    asyncio.run(
        hyb_eng.run_visitor_turn(
            ctx=LoomSessionContext(
                session_id="hyb-sess",
                door_state="closed",
                loom_checkpoint="hyb-ckpt",
            ),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Hi",
        )
    )
    assert hyb_hdrs[0].get("x-loom-session") == "hyb-sess"
    assert hyb_hdrs[0].get("x-loom-checkpoint") == "hyb-ckpt"

    # 5. run_agent_event with native audio suppresses external TTS; allow_tools=False ignores hallucinated tools
    ev_tts: list[str] = []
    ev_round = 0

    def ev_mixed_handler(request: httpx.Request) -> httpx.Response:
        nonlocal ev_round
        if request.url.path == "/v1/chat/completions":
            ev_round += 1
            if ev_round == 1:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "content": "Holding.",
                                            "audio": {
                                                "data": base64.b64encode(
                                                    b"\x05\x06\x07\x08"
                                                ).decode()
                                            },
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
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": "Please wait one moment.",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "halluc",
                                                "function": {
                                                    "name": "notify_occupants",
                                                    "arguments": "{}",
                                                },
                                            }
                                        ],
                                    }
                                }
                            ]
                        }
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            ev_tts.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x02\x00" * 40)
        raise AssertionError(f"Unexpected URL: {request.url}")

    ev_eng = LoomOmniEngine(
        settings=native_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(ev_mixed_handler),
    )
    ev_ctx = LoomSessionContext(session_id="ev-mixed", door_state="closed")
    ev_pcm: list[bytes] = []
    asyncio.run(
        ev_eng.run_agent_event(
            ctx=ev_ctx,
            event_text="Still waiting.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: ev_pcm.append(c),
            allow_tools=True,
        )
    )
    assert b"".join(ev_pcm) == b"\x05\x06\x07\x08"
    assert ev_tts == []

    asyncio.run(
        ev_eng.run_agent_event(
            ctx=ev_ctx,
            event_text="Update.",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            allow_tools=False,
        )
    )
    assert ev_tts == ["Please wait one moment."]

    # 6. run_agent_event Step 2 inline notify_occupants fires notification and suppresses TTS
    s2_calls = 0
    s2_tts: list[str] = []

    def ev_s2_inline_handler(request: httpx.Request) -> httpx.Response:
        nonlocal s2_calls
        if request.url.path == "/v1/chat/completions":
            s2_calls += 1
            if s2_calls == 1:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_end",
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
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": (
                                            'Goodbye. {"name": "notify_occupants", '
                                            '"arguments": {"purpose": "porch check"}}'
                                        )
                                    }
                                }
                            ]
                        }
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            s2_tts.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x01\x00" * 20)
        raise AssertionError(f"Unexpected URL: {request.url}")

    s2_notifs: list[OccupantNotification] = []
    s2_eng = LoomOmniEngine(
        settings=native_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(ev_s2_inline_handler),
    )
    asyncio.run(
        s2_eng.run_agent_event(
            ctx=LoomSessionContext(session_id="ev-s2-inline", door_state="closed"),
            event_text="Check porch.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            on_notification=s2_notifs.append,
            allow_tools=True,
        )
    )
    assert s2_calls == 2
    assert len(s2_notifs) == 1
    assert s2_tts == ["Goodbye."]

    # 7. Step-1 <=28-char preamble + tool call + zero native audio -> Step 2 speaks once (no double speech)
    pre_calls = 0
    pre_tts: list[str] = []

    def preamble_step2_handler(request: httpx.Request) -> httpx.Response:
        nonlocal pre_calls
        if request.url.path == "/v1/chat/completions":
            pre_calls += 1
            if pre_calls == 1:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "content": "One moment.",
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_p",
                                                    "function": {
                                                        "name": "notify_occupants",
                                                        "arguments": '{"purpose":"delivery"}',
                                                    },
                                                }
                                            ],
                                        }
                                    }
                                ]
                            }
                        ]
                    ),
                )
            b64 = base64.b64encode(b"\x0a\x0b\x0c\x0d").decode()
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": "I have let them know.",
                                        "audio": {"data": b64},
                                    }
                                }
                            ]
                        }
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            pre_tts.append(json.loads(request.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x01\x00" * 20)
        raise AssertionError(f"Unexpected URL: {request.url}")

    pre_eng = LoomOmniEngine(
        settings=native_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(preamble_step2_handler),
    )
    pre_pcm: list[bytes] = []
    pre_res = asyncio.run(
        pre_eng.run_visitor_turn(
            ctx=LoomSessionContext(session_id="pre-step2", door_state="closed"),
            pcm16_16k=b"\x00\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: pre_pcm.append(c),
            override_visitor_text="Delivery here.",
        )
    )
    assert pre_calls == 2
    assert pre_tts == []
    assert b"".join(pre_pcm) == b"\x0a\x0b\x0c\x0d"
    assert pre_res.assistant_reply == "One moment. I have let them know."

    # 8. run_agent_event with allow_tools=False + empty reply_text + hallucinated structured tool call
    #    must NOT append synthetic tool messages or launch Step 2.
    no_tool_calls = 0

    def allow_tools_false_handler(request: httpx.Request) -> httpx.Response:
        nonlocal no_tool_calls
        if request.url.path == "/v1/chat/completions":
            no_tool_calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_bad",
                                                "function": {
                                                    "name": "notify_occupants",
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
        raise AssertionError(f"Unexpected URL: {request.url}")

    nt_eng = LoomOmniEngine(
        settings=native_cfg,
        lock=lock,
        metrics=AgentMetrics(passive_mode=True),
        http_transport=httpx.MockTransport(allow_tools_false_handler),
    )
    nt_ctx = LoomSessionContext(session_id="nt-no-step2", door_state="closed")
    asyncio.run(
        nt_eng.run_agent_event(
            ctx=nt_ctx,
            event_text="Status update.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            allow_tools=False,
        )
    )
    assert no_tool_calls == 1
    assert all(m.get("role") != "tool" for m in nt_ctx.messages)
    assert all(not m.get("tool_calls") for m in nt_ctx.messages)


def test_native_audio_state_contextvar_isolation_and_reset_on_exception() -> None:
    from home_voice_agent.loom_engine import _NATIVE_AUDIO_STATE

    lock = load_loom_lock(DEFAULT_LOCK_PATH)
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-native")

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x09\x00" * 40)
        body = json.loads(request.content.decode("utf-8"))
        user_text = body["messages"][-1]["content"]
        if "BOOM" in user_text:
            return httpx.Response(500, text="boom")
        if "WITH_AUDIO" in user_text:
            await asyncio.sleep(0.02)
            b64 = base64.b64encode(b"\x01\x02\x03\x04").decode()
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [{"choices": [{"delta": {"content": "Yes.", "audio": {"data": b64}}}]}]
                ),
            )
        await asyncio.sleep(0.01)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes([{"choices": [{"delta": {"content": "No audio."}}]}]),
        )

    transport = httpx.MockTransport(slow_handler)
    eng_audio = LoomOmniEngine(
        settings=cfg, lock=lock, metrics=AgentMetrics(passive_mode=True), http_transport=transport
    )
    eng_text = LoomOmniEngine(
        settings=cfg, lock=lock, metrics=AgentMetrics(passive_mode=True), http_transport=transport
    )
    eng_err = LoomOmniEngine(
        settings=cfg, lock=lock, metrics=AgentMetrics(passive_mode=True), http_transport=transport
    )

    async def _run() -> None:
        audio_pcm: list[bytes] = []
        text_pcm: list[bytes] = []
        results = await asyncio.gather(
            eng_audio.run_visitor_turn(
                ctx=LoomSessionContext(session_id="cv-a", door_state="closed"),
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda c, _g: audio_pcm.append(c),
                override_visitor_text="WITH_AUDIO",
            ),
            eng_text.run_visitor_turn(
                ctx=LoomSessionContext(session_id="cv-b", door_state="closed"),
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda c, _g: text_pcm.append(c),
                override_visitor_text="TEXT_ONLY",
            ),
            eng_err.run_visitor_turn(
                ctx=LoomSessionContext(session_id="cv-c", door_state="closed"),
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="BOOM",
            ),
            return_exceptions=True,
        )
        assert not isinstance(results[0], BaseException)
        assert not isinstance(results[1], BaseException)
        assert isinstance(results[2], httpx.HTTPStatusError)
        assert b"".join(audio_pcm) == b"\x01\x02\x03\x04"
        assert text_pcm
        assert _NATIVE_AUDIO_STATE.get() is None

    asyncio.run(_run())


def test_readyz_multimodel_mismatch_invalid_json_status_and_voice_scrub() -> None:
    import sys
    from pathlib import Path

    from home_voice_agent.main import _extract_coupled_audio, _sanitize_backend_readiness

    # Multi-model list with no matching model_id must NOT fall back to top-level coupled_audio.
    payload = {
        "coupled_audio": {"speech_ready": True, "tap_ready": True, "ready": True},
        "models": [
            {
                "id": "other-model",
                "loom": {"coupled_audio": {"speech_ready": True, "tap_ready": True, "ready": True}},
            }
        ],
    }
    assert _extract_coupled_audio(payload, "qwen3-omni-thinker") is None

    # Voices are scrubbed by _sanitize_backend_readiness.
    sanitized = _sanitize_backend_readiness(
        {
            "ok": True,
            "engine": "loom_omni",
            "coupled_audio": {
                "speech_ready": True,
                "tap_ready": True,
                "ready": True,
                "voices": ["chelsie", "Bearer super-secret-token"],
            },
        }
    )
    assert "super-secret-token" not in sanitized["coupled_audio"]["voices"][1]

    # /v1/status returning invalid JSON falls back cleanly to /v1/models coupled_audio.
    dev_worker = Path(__file__).resolve().parents[1] / "scripts" / "dev_aec_worker.py"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 13305 and request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "qwen3-omni-thinker",
                            "loom": {
                                "coupled_audio": {
                                    "speech_ready": True,
                                    "tap_ready": True,
                                    "ready": True,
                                }
                            },
                        }
                    ],
                },
            )
        if request.url.port == 13305 and request.url.path == "/v1/status":
            return httpx.Response(200, text="{not-json")
        if request.url.port == 13320 and request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": []})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    async def _run() -> None:
        cfg = Settings(
            passive_mode=True,
            inference_backend="loom_omni",
            loom_omni_url="http://127.0.0.1:13305",
            loom_speech_url="http://127.0.0.1:13320",
            loom_omni_model="qwen3-omni-thinker",
            loom_omni_audio_output_enabled=True,
            loom_omni_tap_mode="required",
            aec_worker_command=f"{sys.executable} {dev_worker} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
            aec_require_native_engine=True,
        )
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(handler))
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.get("/readyz")
                assert resp.status_code == 200
                ca = resp.json()["loom_omni"]["coupled_audio"]
                assert ca["source"] == "models"
                assert ca["tap_ready"] is True
        finally:
            await app.state.aec_pool.close()

    asyncio.run(_run())
