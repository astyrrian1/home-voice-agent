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
from home_voice_agent.metrics import AgentMetrics
from home_voice_agent.omni_engine import (
    LoomOmniEngine,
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


def test_decode_audio_delta_pcm24k_handles_valid_empty_and_malformed() -> None:
    raw_pcm = b"\x01\x02\x03\x04"
    encoded = base64.b64encode(raw_pcm).decode("ascii")
    assert decode_audio_delta_pcm24k({"audio": {"data": encoded}}) == raw_pcm
    assert decode_audio_delta_pcm24k({}) == b""
    assert decode_audio_delta_pcm24k({"audio": {"data": ""}}) == b""
    assert decode_audio_delta_pcm24k({"audio": "not-a-dict"}) == b""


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
    assert hybrid._extra_llm_body() == {"chat_template_kwargs": {"enable_thinking": False}}
    hybrid.bind_verified_models({"models": {"omni": "Qwen/Qwen3-Omni-30B-A3B-Instruct-Q4"}})
    assert hybrid.llm_model_id == "Qwen/Qwen3-Omni-30B-A3B-Instruct-Q4"

    native_cfg = Settings(
        passive_mode=True,
        stack_profile="loom-qwen3-omni-native",
    )
    native = LoomOmniEngine(settings=native_cfg, lock=lock, metrics=metrics)
    assert native.native_audio_output_enabled is True
    assert native.needs_vocoder_cushion is False
    assert native.llm_model_id == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    assert native.build_omni_chat_extras() == {
        "modalities": ["text", "audio"],
        "audio": {"format": "pcm16", "sample_rate": 24000},
    }
    assert native._extra_llm_body() == {
        "chat_template_kwargs": {"enable_thinking": False},
        "modalities": ["text", "audio"],
        "audio": {"format": "pcm16", "sample_rate": 24000},
    }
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
        assert req["chat_template_kwargs"] == {"enable_thinking": False}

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
