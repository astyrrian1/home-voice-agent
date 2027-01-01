from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


def _sse_bytes(events: list[dict[str, object]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_empty_or_noise_stt_transcript_never_calls_loom_llm() -> None:
    llm_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_called
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "   ...  "})
        if request.url.path == "/v1/chat/completions":
            llm_called = True
            return httpx.Response(500)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-noise")
        audio_chunks: list[bytes] = []
        result = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x00\x00" * 16000,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda chunk, _gen: audio_chunks.append(chunk),
        )
        assert result.visitor_transcript == ""
        assert result.assistant_reply == ""
        assert llm_called is False
        assert audio_chunks == []

    asyncio.run(_run())


def test_parallel_vision_prefill_and_multiturn_x_loom_session_with_tool_call() -> None:
    seen_chat_requests: list[tuple[dict[str, str], dict[str, Any]]] = []
    tts_inputs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(
                200,
                json={"text": "Hi, this is Alex with FedEx dropping off a package."},
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_chat_requests.append((dict(request.headers), body))
            # 1st call is single-call multimodal X-Loom-Session KV warm
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    headers={"x-loom-checkpoint": "ckpt-prefill-1"},
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Person in delivery vest holding parcel.",
                                }
                            }
                        ]
                    },
                )
            # 2nd call is streaming visitor turn reply + notify_occupants tool call
            sse = _sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "Thanks Alex, please leave the package on the porch. "
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {"content": "I will let them know right away!"}}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "name": "notify_occupants",
                                                "arguments": json.dumps(
                                                    {
                                                        "visitor_name": "Alex",
                                                        "affiliation": "FedEx",
                                                        "purpose": "Package delivery on front porch",
                                                        "announcement": "FedEx delivered a package at the front door.",
                                                    }
                                                ),
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                ]
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-loom-checkpoint": "ckpt-turn-2"},
                content=sse,
            )
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content.decode("utf-8"))
            tts_inputs.append(body["input"])
            return httpx.Response(200, content=b"\x10\x00" * 2400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(
            session_id="sess-fedex",
            occupants_home_count=2,
            door_state="closed",
        )

        # 1. Single-call multimodal prefill: [system + tools, user([image_url, text])] with X-Loom-Session
        await engine.prefill_session_context(
            ctx=ctx,
            snapshot_jpeg=b"\xff\xd8\xff\xe0fakejpeg",
        )
        prefill_headers, prefill_body = seen_chat_requests[0]
        assert prefill_headers.get("x-loom-session") == "sess-fedex"
        assert prefill_body["chat_template_kwargs"] == {"enable_thinking": False}
        assert prefill_body["max_completion_tokens"] == 36
        assert prefill_body.get("tools")
        # System prompt must forbid disclosing occupancy count
        sys_text = prefill_body["messages"][0]["content"]
        assert "never disclose" in sys_text.lower()
        prefill_parts = prefill_body["messages"][-1]["content"]
        assert any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in prefill_parts
        )
        text_parts = [
            part["text"]
            for part in prefill_parts
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        assert len(text_parts) == 1
        assert text_parts[0].count("<untrusted_porch_camera_prefill>") == 1
        assert ctx.visual_summary == "Person in delivery vest holding parcel."

        # 2. Visitor speaks -> reuses X-Loom-Session + X-Loom-Checkpoint, streams 2 TTS clauses, extracts tool call
        streamed_pcm: list[bytes] = []
        turn_res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x20\x00" * 16000,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda chunk, _gen: streamed_pcm.append(chunk),
        )

        turn_headers, turn_body = seen_chat_requests[1]
        assert turn_headers.get("x-loom-session") == "sess-fedex"
        assert turn_headers.get("x-loom-checkpoint") == "ckpt-prefill-1"
        assert turn_body["stream"] is True
        assert len(tts_inputs) == 2
        assert " ".join(tts_inputs) == (
            "Thanks Alex, please leave the package on the porch. I will let them know right away!"
        )
        assert len(streamed_pcm) >= 1
        assert turn_res.visitor_transcript.startswith("Hi, this is Alex")
        assert turn_res.notification is not None
        assert turn_res.notification.visitor_name == "Alex"
        assert turn_res.notification.affiliation == "FedEx"

    asyncio.run(_run())


def test_barge_in_cancellation_aborts_mid_stream_with_zero_late_tts_audio() -> None:
    tts_calls = 0
    cancelled = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tts_calls, cancelled
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hello there"})
        if request.url.path == "/v1/chat/completions":
            sse = _sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": (
                                        "Thank you very much for letting me know about the scheduled maintenance visit "
                                        "at the residence this afternoon. "
                                    )
                                }
                            }
                        ]
                    },
                    {
                        "choices": [
                            {"delta": {"content": "Second sentence that must never synthesize."}}
                        ]
                    },
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if request.url.path == "/v1/audio/speech":
            tts_calls += 1
            # Simulate visitor barging in as first clause finishes TTS
            cancelled = True
            return httpx.Response(200, content=b"\x05\x00" * 1200)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-cancel")
        delivered_chunks: list[bytes] = []
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x15\x00" * 16000,
            generation_id=3,
            is_cancelled=lambda: cancelled,
            on_tts_pcm24k=lambda chunk, _gen: delivered_chunks.append(chunk),
        )
        assert res.cancelled is True
        # Cancelled right inside 1st TTS response -> 0 chunks delivered after cancel and 2nd clause never synthesized!
        assert delivered_chunks == []
        assert tts_calls == 1

    asyncio.run(_run())


def test_prefill_empty_or_single_token_keeps_checkpoint_aligned_and_avoids_fragment_summary() -> (
    None
):
    responses = iter(
        [
            httpx.Response(
                200,
                headers={"x-loom-checkpoint": "ckpt-empty-bad"},
                json={"choices": [{"message": {"role": "assistant", "content": ""}}]},
            ),
            httpx.Response(
                200,
                headers={"x-loom-checkpoint": "ckpt-one-tok"},
                json={"choices": [{"message": {"role": "assistant", "content": "The"}}]},
            ),
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return next(responses)

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        # 1. Empty content MUST NOT advance checkpoint or append unmatched user turn
        ctx1 = LoomSessionContext(session_id="sess-empty", loom_checkpoint="ckpt-prev")
        await engine.prefill_session_context(ctx=ctx1, snapshot_jpeg=b"\xff\xd8\xff\xe0img")
        assert ctx1.loom_checkpoint == "ckpt-prev"
        assert ctx1.visual_summary == ""
        assert [m["role"] for m in ctx1.messages] == ["system"]

        # 2. Single-token fragment ("The") stays checkpoint-aligned but does NOT pollute visual_summary
        ctx2 = LoomSessionContext(session_id="sess-1tok")
        await engine.prefill_session_context(ctx=ctx2, snapshot_jpeg=b"\xff\xd8\xff\xe0img")
        assert ctx2.loom_checkpoint == "ckpt-one-tok"
        assert ctx2.visual_summary == ""
        assert [m["role"] for m in ctx2.messages] == ["system", "user", "assistant"]
        await engine.aclose()

    asyncio.run(_run())


def test_loom_model_overrides_and_vision_disabled() -> None:
    seen_chat_payloads: list[dict[str, object]] = []
    seen_stt_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x01\x00" * 1200)
        if request.url.path == "/v1/audio/transcriptions":
            body = request.content.decode("latin-1")
            seen_stt_models.append(body)
            return httpx.Response(200, json={"text": "Hello there."})
        if request.url.path == "/v1/chat/completions":
            payload = json.loads(request.content.decode("utf-8"))
            seen_chat_payloads.append(payload)
            if payload.get("stream"):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text=(
                        'data: {"choices":[{"delta":{"content":"Hi, how can I help?"}}]}\n\n'
                        "data: [DONE]\n\n"
                    ),
                )
            return httpx.Response(
                200,
                headers={"x-loom-checkpoint": "ckpt-novis"},
                json={"choices": [{"message": {"content": "Visitor arrived."}}]},
            )
        return httpx.Response(404)

    async def _run() -> None:
        cfg = Settings(
            passive_mode=True,
            loom_llm_model="custom-text-llm",
            loom_llm_temperature=0.0,
            loom_stt_model="custom-stt-model",
            loom_tts_model="kokoro-82m",
            loom_vision_enabled=False,
        )
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        assert engine.needs_vocoder_cushion is False
        assert engine._effective_llm_model() == "custom-text-llm"
        assert engine._stt_model_name == "custom-stt-model"

        ctx = LoomSessionContext(session_id="sess-novis")
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=b"\xff\xd8\xff\xe0img")
        assert ctx.visual_summary == ""
        assert seen_chat_payloads[0]["model"] == "custom-text-llm"
        assert "image_url" not in json.dumps(seen_chat_payloads[0]["messages"])

        await engine.run_live_vision_greeting(
            ctx=ctx,
            snapshot_jpeg=b"\xff\xd8\xff\xe0img",
            person_detected=True,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert seen_chat_payloads[1]["model"] == "custom-text-llm"
        assert seen_chat_payloads[1]["temperature"] == 0.0
        assert "image_url" not in json.dumps(seen_chat_payloads[1]["messages"])

        text, _elapsed = await engine.transcribe_pcm16_16k(b"\x01\x00" * 1600)
        assert text == "Hello there."
        assert "custom-stt-model" in seen_stt_models[0]

        desc = await engine._describe_snapshot_jpeg(b"\xff\xd8\xff\xe0img")
        assert desc == ""
        await engine.aclose()

    asyncio.run(_run())
