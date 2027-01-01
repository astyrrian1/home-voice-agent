from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import extract_ready_clause, normalize_and_pad_stt_pcm16_16k
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


class _AsyncChunkStream(httpx.AsyncByteStream):
    def __init__(self, iterator: AsyncIterator[bytes]) -> None:
        self._iterator = iterator

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._iterator:
            yield chunk


def test_extract_ready_clause_splits_first_sentence_early_and_blocks_tool_leaks() -> None:
    # First clause flushes early at sentence-terminal boundary (>= 5 chars, allowing "Got it."/"Sure!")
    clause, rem = extract_ready_clause(
        "The household has been notified; I hope you enjoy the afternoon.",
        is_first_clause=True,
    )
    assert clause == "The household has been notified;"
    assert rem == "I hope you enjoy the afternoon."

    # Comma at >= 12 chars flushes early for fast TTFA; shorter comma (<12) stays held
    clause2, rem2 = extract_ready_clause(
        "Hello there, how can I help you today?",
        is_first_clause=True,
    )
    assert clause2 == "Hello there,"
    assert rem2 == "how can I help you today?"
    assert extract_ready_clause("Well, hello there", is_first_clause=True) == (
        None,
        "Well, hello there",
    )

    # Inline JSON tool markers and notify_occupants are never flushed as spoken clauses
    clause3, _ = extract_ready_clause(
        '{"tool_name":"notify_occupants","parameters":{"purpose":"Parcel."}} Next text.',
        is_first_clause=True,
    )
    assert clause3 is None
    assert extract_ready_clause("Sure! notify_occupants now.", is_first_clause=True) == (
        None,
        "Sure! notify_occupants now.",
    )
    assert extract_ready_clause("Sure! {pending", is_first_clause=True) == (
        None,
        "Sure! {pending",
    )
    assert extract_ready_clause("Sure! pending}", is_first_clause=True) == (
        None,
        "Sure! pending}",
    )

    # Short sentence-terminal openings flush immediately
    clause4, rem4 = extract_ready_clause(
        "Got it. I have notified the household about your parcel. Please leave it by the door.",
        is_first_clause=True,
    )
    assert clause4 == "Got it."
    assert rem4 == "I have notified the household about your parcel. Please leave it by the door."
    assert extract_ready_clause("Sure! I'll let them know.", is_first_clause=True) == (
        "Sure!",
        "I'll let them know.",
    )
    assert extract_ready_clause("Howdy! How can I help?", is_first_clause=True) == (
        "Howdy!",
        "How can I help?",
    )

    # First clause splits early on comma/em-dash once prefix reaches >= 12 chars
    clause5, rem5 = extract_ready_clause(
        "I have let the household know, and someone should be right out.",
        is_first_clause=True,
    )
    assert clause5 == "I have let the household know,"
    assert rem5 == "and someone should be right out."

    clause6, rem6 = extract_ready_clause(
        "I'm the automated concierge—how can I help you today?",
        is_first_clause=True,
    )
    assert clause6 == "I'm the automated concierge—"
    assert rem6 == "how can I help you today?"

    # Long unpunctuated first clause (>=28 chars soft cap) splits cleanly at a natural phrase boundary
    clause7, rem7 = extract_ready_clause(
        "I'm afraid I can only notify the household if you have a specific reason for stopping by.",
        is_first_clause=True,
    )
    assert clause7 == "I'm afraid I can only notify the household"
    assert rem7 == "if you have a specific reason for stopping by."

    clause8, rem8 = extract_ready_clause(
        "I understand, but I must ask if there is anything I can help you with regarding a delivery.",
        is_first_clause=True,
    )
    assert clause8 == "I understand,"
    assert rem8 == "but I must ask if there is anything I can help you with regarding a delivery."

    # Soft cap at 28 chars triggers phrase-boundary split without waiting for 42 chars
    soft_clause, soft_rem = extract_ready_clause(
        "I will go let them know that you arrived",
        is_first_clause=True,
    )
    assert soft_clause == "I will go let them know"
    assert soft_rem == "that you arrived"

    # Hard fallback (>=52 chars with no punctuation or conjunction) splits on a word boundary
    clause9, rem9 = extract_ready_clause(
        "Please wait outside on the front steps near the porch",
        is_first_clause=True,
    )
    assert clause9 is not None
    assert len(clause9) >= 12
    assert not clause9.endswith(" ")
    assert rem9 != ""

    # Short natural openings flush immediately on sentence boundary
    assert extract_ready_clause("Good morning, Alex. How can I help?", is_first_clause=True) == (
        "Good morning, Alex.",
        "How can I help?",
    )
    assert extract_ready_clause("I'm the house manager. Welcome!", is_first_clause=True) == (
        "I'm the house manager.",
        "Welcome!",
    )
    assert extract_ready_clause("Got it. I'll let them know right away. Next.", is_first_clause=True) == (
        "Got it.",
        "I'll let them know right away. Next.",
    )
    # Short unpunctuated phrase under soft cap stays buffered
    assert extract_ready_clause("Please wait right here", is_first_clause=True) == (
        None,
        "Please wait right here",
    )


def test_midstream_completed_inline_json_tool_streams_reply_immediately_and_records_tool_history() -> (
    None
):
    from home_voice_agent.loom_text import extract_completed_inline_tool_prefix

    # Unclosed or malformed brace never strips mid-stream
    partial = '{"name":"notify_occupants","purpose":"Package'
    assert extract_completed_inline_tool_prefix(partial) == (partial, None, False)

    # Complete JSON object + trailing text strips cleanly and extracts notification
    complete = (
        '{"name":"notify_occupants","visitor_name":"Alex","purpose":"FedEx parcel"}\n'
        "I see. A package delivery."
    )
    stripped, notif, end_req = extract_completed_inline_tool_prefix(complete)
    assert stripped == "I see. A package delivery."
    assert notif is not None
    assert notif.visitor_name == "Alex"
    assert notif.purpose == "FedEx parcel"
    assert end_req is False

    # Trailing incomplete JSON object prevents stripping and holds notification until complete
    mixed = '{"name":"notify_occupants","purpose":"Parcel"} Next {"pending":'
    assert extract_completed_inline_tool_prefix(mixed) == (mixed, None, False)

    # Markdown-fenced inline JSON tool unwraps cleanly without leaking "json" or backticks
    fenced = '```json\n{"name":"notify_occupants","purpose":"Delivery"}\n```\nI will let them know.'
    f_stripped, f_notif, f_end = extract_completed_inline_tool_prefix(fenced)
    assert f_stripped == "I will let them know."
    assert f_notif is not None
    assert f_notif.purpose == "Delivery"
    assert f_end is False

    # Incomplete markdown fence holds safely without emitting "json"
    open_fenced = '```json\n{"name":"notify_occupants","purpose":"Delivery"}\nNext text.'
    assert extract_completed_inline_tool_prefix(open_fenced) == (open_fenced, None, False)

    # stay_silent mid-stream is never stripped so silent rollback stays intact
    silent_call = '{"name":"stay_silent","reason":"passerby"} Trailing words.'
    assert extract_completed_inline_tool_prefix(silent_call) == (silent_call, None, False)

    # Pythonic inline calls strip mid-stream when balanced, hold when unbalanced or stay_silent
    py_call = 'notify_occupants(purpose="FedEx delivery (side gate)") I see. A package!'
    py_stripped, py_notif, py_end = extract_completed_inline_tool_prefix(py_call)
    assert py_stripped == "I see. A package!"
    assert py_notif is not None
    assert py_notif.purpose == "FedEx delivery (side gate)"
    assert py_end is False
    py_partial = 'notify_occupants(purpose="FedEx delivery'
    assert extract_completed_inline_tool_prefix(py_partial) == (py_partial, None, False)
    py_silent = 'stay_silent(reason="waiting") Trailing words.'
    assert extract_completed_inline_tool_prefix(py_silent) == (py_silent, None, False)

    tts_inputs: list[str] = []
    notified_before_stream_end: list[bool] = []
    stream_done = False

    async def _sse_chunks() -> AsyncIterator[bytes]:
        nonlocal stream_done
        parts = [
            '{"name":"notify_occupants","visitor_name":"Alex",',
            '"affiliation":"FedEx","purpose":"Signature parcel"}\n',
            "I see. A package delivery. ",
            "I'll let the household know right away. ",
            "Please wait a moment.",
        ]
        for part in parts:
            yield (
                f"data: {json.dumps({'choices': [{'delta': {'content': part}}]})}\n\n"
            ).encode()
            await asyncio.sleep(0.01)
        stream_done = True
        yield b"data: [DONE]\n\n"

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_AsyncChunkStream(_sse_chunks()),
            )
        if req.url.path == "/v1/audio/speech":
            body = json.loads(req.content.decode("utf-8"))
            tts_inputs.append(str(body.get("input") or ""))
            return httpx.Response(200, content=b"\x08\x00" * 960)
        raise AssertionError(f"Unexpected URL: {req.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="sess-inline-fast")
        notifs: list[object] = []

        def _on_notify(n: object) -> None:
            notified_before_stream_end.append(not stream_done)
            notifs.append(n)

        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="FedEx package needing a signature.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            on_notification=_on_notify,
        )
        assert len(notifs) == 1
        assert notified_before_stream_end == [True]
        assert res.notification is not None
        assert tts_inputs
        assert all("notify_occupants" not in s and "{" not in s for s in tts_inputs)
        assert tts_inputs[0] == "I see."
        # Prefix-cache mode (no X-Loom-Checkpoint): keep raw assistant turn verbatim for KV hit
        # while ctx.notified_occupants prevents duplicate notifications and res.assistant_reply is clean.
        assert ctx.notified_occupants is True
        assert ctx.messages[-1]["role"] == "assistant"
        assert "notify_occupants" in str(ctx.messages[-1]["content"])
        assert "{" not in res.assistant_reply
        assert "notify_occupants" not in res.assistant_reply
        await engine.aclose()

    asyncio.run(_run())


def test_inline_tool_only_step2_preserves_kv_prefix_without_checkpoint() -> None:
    seen_step2_msgs: list[dict[str, object]] = []
    raw_inline = '{"name":"notify_occupants","purpose":"Parcel delivery"}'

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            msgs = body["messages"]
            if len(msgs) == 2:
                sse = f"data: {json.dumps({'choices': [{'delta': {'content': raw_inline}}]})}\n\ndata: [DONE]\n\n"
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse.encode(),
                )
            seen_step2_msgs.extend(msgs)
            sse2 = (
                b'data: {"choices":[{"delta":{"content":"I let them know about your parcel."}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse2,
            )
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x08\x00" * 960)
        raise AssertionError(f"Unexpected URL: {req.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="sess-inline-kv-s2")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="I have a parcel delivery.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert res.notification is not None
        assert "parcel" in res.assistant_reply.lower()
        assert "{" not in res.assistant_reply
        # Step 2 must keep Step 1's raw inline assistant message verbatim to preserve KV cache!
        assert seen_step2_msgs[2] == {"role": "assistant", "content": raw_inline}
        assert seen_step2_msgs[3]["role"] == "user"
        assert "household_notified" in str(seen_step2_msgs[3]["content"])
        await engine.aclose()

    asyncio.run(_run())


def test_inline_tool_call_rolls_back_checkpoint_and_runs_dynamic_step2_llm() -> None:
    seen_checkpoints: list[str] = []
    tts_requests: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/audio/speech":
            body = json.loads(req.content.decode("utf-8"))
            tts_requests.append(str(body.get("input") or ""))
            return httpx.Response(200, content=b"\x10\x00" * 1920)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            seen_checkpoints.append(req.headers.get("x-loom-checkpoint", ""))
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    headers={"x-loom-checkpoint": "ckpt-prefill-1826"},
                    json={"choices": [{"message": {"content": "SCENE: Visitor on porch."}}]},
                )
            last_msg = body["messages"][-1]
            if last_msg.get("role") == "tool":
                # Dynamic Step-2 post-tool continuation (zero static canned phrases!)
                sse_step2 = (
                    b'data: {"choices":[{"delta":{"content":"I have let them know about the solar estimate; lovely afternoon out there!"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    headers={
                        "content-type": "text/event-stream",
                        "x-loom-checkpoint": "ckpt-step2-good",
                    },
                    content=sse_step2,
                )
            last_user = str(last_msg["content"])
            if "solar" in last_user.lower():
                # Emit inline JSON tool call with a NEW checkpoint that contains raw JSON tokens
                sse = (
                    b'data: {"choices":[{"delta":{"content":"{\\"tool_name\\":\\"notify_occupants\\",\\"parameters\\":{\\"purpose\\":\\"Solar estimate\\",\\"announcement\\":\\"Solar visitor\\"}}"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    headers={
                        "content-type": "text/event-stream",
                        "x-loom-checkpoint": "ckpt-inline-json-bad",
                    },
                    content=sse,
                )
            sse2 = (
                b'data: {"choices":[{"delta":{"content":"Have a great afternoon!"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={
                    "content-type": "text/event-stream",
                    "x-loom-checkpoint": "ckpt-turn2-good",
                },
                content=sse2,
            )
        raise AssertionError(f"Unexpected URL: {req.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        assert not hasattr(engine, "warm_static_tts_cache")

        ctx = LoomSessionContext(session_id="sess-ckpt-rollback")
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=b"\xff\xd8\xff\xd9")
        assert ctx.loom_checkpoint == "ckpt-prefill-1826"

        # Turn 1: inline JSON tool call -> rolls back ckpt-inline-json-bad to ckpt-prefill-1826
        # and executes dynamic Step-2 LLM + live TTS (no static fallback phrase!)
        pcm_turn1: list[bytes] = []
        res1 = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: pcm_turn1.append(c),
            override_visitor_text="We offer rooftop solar estimates.",
        )
        assert res1.notification is not None
        assert "solar estimate" in res1.assistant_reply.lower()
        assert pcm_turn1
        assert len(tts_requests) >= 1  # Live dynamic TTS, never static cache
        # Step-2 request MUST have received rolled-back ckpt-prefill-1826 (not ckpt-inline-json-bad)!
        assert seen_checkpoints[1] == "ckpt-prefill-1826"
        assert ctx.loom_checkpoint == "ckpt-step2-good"

        # Turn 2 continues cleanly from ckpt-step2-good
        res2 = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Okay thanks, goodbye.",
        )
        assert "afternoon" in res2.assistant_reply.lower()
        assert seen_checkpoints[-1] == "ckpt-step2-good"
        await engine.aclose()

    asyncio.run(_run())


def test_llm_sse_reader_overlaps_concurrently_with_clause1_tts_and_cancels_cleanly() -> None:
    tts_started = asyncio.Event()
    llm_finished = asyncio.Event()
    llm_completed_during_tts = False

    class _OverlapTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal llm_completed_during_tts
            if request.url.path == "/v1/chat/completions":

                async def _sse() -> AsyncIterator[bytes]:
                    yield (
                        b'data: {"choices":[{"delta":{"content":"The household has been notified; "}}]}\n\n'
                    )
                    # Wait until Clause 1 TTS actually starts, then emit Clause 2 while TTS is still in flight
                    await asyncio.wait_for(tts_started.wait(), timeout=2.0)
                    yield (
                        b'data: {"choices":[{"delta":{"content":"I hope you enjoy the sunshine."}}]}\n\n'
                    )
                    yield b"data: [DONE]\n\n"
                    llm_finished.set()

                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_AsyncChunkStream(_sse()),
                )
            if request.url.path == "/v1/audio/speech":
                body = json.loads((await request.aread()).decode("utf-8"))
                spoken = str(body.get("input") or "")

                async def _pcm() -> AsyncIterator[bytes]:
                    nonlocal llm_completed_during_tts
                    if "notified" in spoken:
                        tts_started.set()
                        # If LLM reader is concurrent (not blocked awaiting Clause 1 TTS), llm_finished sets now!
                        await asyncio.wait_for(llm_finished.wait(), timeout=2.0)
                        llm_completed_during_tts = True
                    yield b"\x12\x00" * 960

                return httpx.Response(
                    200,
                    headers={"content-type": "application/octet-stream"},
                    stream=_AsyncChunkStream(_pcm()),
                )
            raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_OverlapTransport(),
        )
        ctx = LoomSessionContext(session_id="sess-overlap")
        chunks: list[bytes] = []
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: chunks.append(c),
            override_visitor_text="Package for you.",
        )
        assert llm_completed_during_tts is True
        assert len(chunks) == 2
        assert "notified" in res.assistant_reply
        assert "sunshine" in res.assistant_reply
        await engine.aclose()

    asyncio.run(_run())


def test_numpy_stt_normalization_matches_int16_bounds_and_padding() -> None:
    assert normalize_and_pad_stt_pcm16_16k(b"") == b""
    assert normalize_and_pad_stt_pcm16_16k(b"\x01") == b""

    # Quiet tone boosted smoothly toward target_peak=14000 capped by max_gain=3.5
    raw = struct.pack("<6h", 0, 2000, -2000, 1000, -1000, 500)
    out = normalize_and_pad_stt_pcm16_16k(raw, pad_bytes=8)
    assert out[:8] == b"\x00" * 8
    assert out[-8:] == b"\x00" * 8
    vals = list(struct.unpack("<6h", out[8:-8]))
    assert vals == [0, 7000, -7000, 3500, -3500, 1750]


def test_llm_stream_exception_cancels_inflight_tts_task_and_propagates_primary_error() -> None:
    tts_started = asyncio.Event()
    tts_cancelled = False

    class _FailMidStreamTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/chat/completions":

                async def _sse() -> AsyncIterator[bytes]:
                    yield (
                        b'data: {"choices":[{"delta":{"content":"The household has been notified; "}}]}\n\n'
                    )
                    await asyncio.wait_for(tts_started.wait(), timeout=2.0)
                    raise httpx.ReadTimeout("simulated LLM timeout")

                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_AsyncChunkStream(_sse()),
                )
            if request.url.path == "/v1/audio/speech":

                async def _pcm() -> AsyncIterator[bytes]:
                    nonlocal tts_cancelled
                    tts_started.set()
                    try:
                        await asyncio.sleep(10.0)
                        yield b"\x00\x00" * 960
                    except asyncio.CancelledError:
                        tts_cancelled = True
                        raise

                return httpx.Response(
                    200,
                    headers={"content-type": "application/octet-stream"},
                    stream=_AsyncChunkStream(_pcm()),
                )
            raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_FailMidStreamTransport(),
        )
        ctx = LoomSessionContext(session_id="sess-unwind")
        with pytest.raises(httpx.ReadTimeout, match="simulated LLM timeout"):
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Hello there.",
            )
        assert tts_cancelled is True
        await engine.aclose()

    asyncio.run(_run())


def test_mid_stream_barge_in_cancellation_aborts_overlapped_tts_cleanly() -> None:
    tts_started = asyncio.Event()
    cancelled_flag = False

    class _CancelTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/chat/completions":

                async def _sse() -> AsyncIterator[bytes]:
                    nonlocal cancelled_flag
                    yield (
                        b'data: {"choices":[{"delta":{"content":"The household has been notified; "}}]}\n\n'
                    )
                    await asyncio.wait_for(tts_started.wait(), timeout=2.0)
                    cancelled_flag = True
                    yield b'data: {"choices":[{"delta":{"content":"More text."}}]}\n\n'
                    yield b"data: [DONE]\n\n"

                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_AsyncChunkStream(_sse()),
                )
            if request.url.path == "/v1/audio/speech":

                async def _pcm() -> AsyncIterator[bytes]:
                    tts_started.set()
                    yield b"\x10\x00" * 960
                    await asyncio.sleep(5.0)

                return httpx.Response(
                    200,
                    headers={"content-type": "application/octet-stream"},
                    stream=_AsyncChunkStream(_pcm()),
                )
            raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_CancelTransport(),
        )
        ctx = LoomSessionContext(session_id="sess-cancel")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: cancelled_flag,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Hello there.",
        )
        assert res.cancelled is True
        await engine.aclose()

    asyncio.run(_run())


def test_resize_snapshot_jpeg_downscales_oversized_frames_and_prefill_uses_one_token() -> None:
    import io

    import av
    import numpy as np

    from home_voice_agent.loom_engine import _resize_snapshot_jpeg_if_needed

    def _make_jpeg(w: int, h: int) -> bytes:
        arr = np.full((h, w, 3), 120, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        buf = io.BytesIO()
        with av.open(buf, mode="w", format="image2pipe") as container:
            st = container.add_stream("mjpeg", rate=1)
            st.width, st.height, st.pix_fmt = w, h, "yuvj420p"
            for pkt in st.encode(frame):
                container.mux(pkt)
            for pkt in st.encode():
                container.mux(pkt)
        return buf.getvalue()

    big = _make_jpeg(2048, 1152)
    shrunk = _resize_snapshot_jpeg_if_needed(big, max_width=1024)
    with av.open(io.BytesIO(shrunk), mode="r") as dec:
        f = next(dec.decode(video=0))
    assert (f.width, f.height) == (1024, 576)

    small = _make_jpeg(640, 360)
    assert _resize_snapshot_jpeg_if_needed(small, max_width=1024) == small
    assert _resize_snapshot_jpeg_if_needed(b"\xff\xd8\xff\xe0mock", max_width=1024) == (
        b"\xff\xd8\xff\xe0mock"
    )

    seen_max_tokens: list[int | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            seen_max_tokens.append(body.get("max_completion_tokens"))
            return httpx.Response(
                200,
                headers={"x-loom-checkpoint": "ckpt-1"},
                json={"choices": [{"message": {"content": "SCENE: Porch."}}]},
            )
        raise AssertionError(f"Unexpected request: {req.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_vision_max_width=640)
        seen_image_sizes: list[tuple[int, int]] = []

        def size_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/chat/completions":
                import base64

                body = json.loads(req.content.decode("utf-8"))
                seen_max_tokens.append(body.get("max_completion_tokens"))
                for part in body["messages"][-1]["content"]:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        raw = base64.b64decode(url.split(",", 1)[1])
                        with av.open(io.BytesIO(raw), mode="r") as dec:
                            fr = next(dec.decode(video=0))
                            seen_image_sizes.append((fr.width, fr.height))
                return httpx.Response(
                    200,
                    headers={"x-loom-checkpoint": "ckpt-1"},
                    json={"choices": [{"message": {"content": "SCENE: Porch."}}]},
                )
            raise AssertionError(f"Unexpected request: {req.url}")

        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(size_handler),
        )
        ctx = LoomSessionContext(session_id="sess-prefill-1tok")
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=big)
        assert seen_max_tokens == [36]
        assert seen_image_sizes == [(640, 360)]
        await engine.aclose()

    asyncio.run(_run())


def test_live_backchannel_jitter_buffer_respects_cushion_scale() -> None:
    from home_voice_agent.go2rtc_bridge import Go2RtcBridge
    from home_voice_agent.ha_ws import HomeAssistantBridge
    from home_voice_agent.orchestrator import DoorbellOrchestrator
    from home_voice_agent.zones import VoiceZoneConfig

    async def _check_scale(scale: float, expected_frames: int) -> None:
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            tts_vocoder_cushion_scale=scale,
            aec_require_native_engine=False,
        )
        transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={}))
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        go2rtc = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=True,
            http_transport=transport,
        )
        loom = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        orch = DoorbellOrchestrator(settings=cfg, ha=ha, loom=loom, go2rtc=go2rtc)
        orch.ha.ai_enabled = True
        orch.ha.door_open = False
        orch._cached_greeting_pcm24k = b"\x00\x00" * 480
        zone = VoiceZoneConfig(
            zone_id="front_door",
            display_name="Front Door",
            go2rtc_rtsp_url=cfg.go2rtc_rtsp_url,
            go2rtc_talk_stream=cfg.go2rtc_talk_stream,
            aec_stream_delay_ms=120,
            half_duplex_mode=False,
        )

        async def _fake_acquire_aec(*_args: object, **_kwargs: object) -> None:
            return None

        async def _fake_release_aec(*_args: object, **_kwargs: object) -> None:
            return None

        orch._acquire_aec = _fake_acquire_aec  # type: ignore[method-assign]
        orch._release_aec = _fake_release_aec  # type: ignore[method-assign]

        async def _fake_ensure_talk_drain(*_args: object, **_kwargs: object) -> bool:
            return False

        go2rtc.ensure_talk_drain = _fake_ensure_talk_drain  # type: ignore[method-assign]
        captured_frames: list[int] = []
        orig_cls = __import__(
            "home_voice_agent.orchestrator", fromlist=["DoorbellSpeakerQueue"]
        ).DoorbellSpeakerQueue

        class _CapturingQueue(orig_cls):  # type: ignore[valid-type, misc]
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)
                captured_frames.append(self._jitter_buffer_frames)

        import home_voice_agent.orchestrator as orch_mod

        orch_mod.DoorbellSpeakerQueue = _CapturingQueue  # type: ignore[misc]
        try:
            ok, detail = await orch._admit_duplex_session_locked(
                zone=zone,
                trigger_reason="test",
                trigger_event_id="evt-1",
                extra_context="",
                preempted=False,
            )
            assert (ok, detail) == (False, "talk_drain_failed")
            assert captured_frames == [expected_frames]
        finally:
            orch_mod.DoorbellSpeakerQueue = orig_cls  # type: ignore[misc]
            await loom.aclose()
            await go2rtc.aclose()
            await ha.aclose()

    asyncio.run(_check_scale(0.0, 0))
    asyncio.run(_check_scale(1.0, 33))


def test_detect_verbal_notification_claim_catches_them_and_everyone_without_false_positives() -> (
    None
):
    from home_voice_agent.loom_text import detect_verbal_notification_claim

    assert detect_verbal_notification_claim("Got it, thank you. I'll let them know right away.")
    assert detect_verbal_notification_claim("I'm alerting everyone inside now.")
    assert detect_verbal_notification_claim("I have notified the household.")

    assert not detect_verbal_notification_claim("I'll let you know if anything changes.")
    assert not detect_verbal_notification_claim("Have a good afternoon!")
    assert not detect_verbal_notification_claim("You can let them know yourself.")
    assert not detect_verbal_notification_claim("No thank you, we aren't interested.")


def test_leading_silence_trimmer_and_stream_tts_clause_cancellation() -> None:
    from home_voice_agent.dsp import FRAME_BYTES_24K, LeadingSilenceTrimmer

    silence_frame = struct.pack("<480h", *([1, -1] * 240))
    speech_frame = struct.pack("<480h", *([1000, -1000] * 240))
    assert len(silence_frame) == FRAME_BYTES_24K
    assert len(speech_frame) == FRAME_BYTES_24K

    # 1. 100 ms leading silence (5 frames) -> drops 4 frames (80 ms), keeps 1 lookback + speech
    trimmer = LeadingSilenceTrimmer()
    pcm_in = silence_frame * 5 + speech_frame * 2
    emitted = trimmer.push(pcm_in)
    assert emitted == silence_frame + speech_frame * 2
    assert trimmer.push(speech_frame) == speech_frame
    assert trimmer.flush() == b""

    # 2. 460 ms leading silence (23 frames > max_trim_frames=15) -> drops 15 frames, keeps rest
    trimmer_cap = LeadingSilenceTrimmer(max_trim_frames=15)
    long_in = silence_frame * 23 + speech_frame
    emitted_cap = trimmer_cap.push(long_in)
    assert emitted_cap == silence_frame * 8 + speech_frame
    assert trimmer_cap.flush() == b""

    # 3. All-quiet / tiny mock PCM -> push holds, flush emits verbatim
    mock_pcm = b"\x04\x00" * 960
    trimmer_mock = LeadingSilenceTrimmer()
    assert trimmer_mock.push(mock_pcm) == b""
    assert trimmer_mock.flush() == mock_pcm

    # 4. Cancellation during stream_tts_clause must NOT flush held silence
    cancelled = False
    collected: list[bytes] = []

    async def _quiet_stream() -> AsyncIterator[bytes]:
        nonlocal cancelled
        yield silence_frame * 2
        cancelled = True
        yield silence_frame * 2

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, stream=_AsyncChunkStream(_quiet_stream()))
        raise AssertionError(f"Unexpected URL: {req.url}")

    async def _run_cancel() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ok = await engine.stream_tts_clause(
            "Hello there.",
            generation_id=1,
            is_cancelled=lambda: cancelled,
            on_tts_pcm24k=lambda chunk, _g: collected.append(chunk),
        )
        assert ok is False
        assert collected == []
        await engine.aclose()

    asyncio.run(_run_cancel())


def test_tier2_review_regression_guards() -> None:
    from home_voice_agent.dsp import FRAME_BYTES_24K, LeadingSilenceTrimmer
    from home_voice_agent.loom_text import (
        detect_verbal_notification_claim,
        extract_completed_inline_tool_prefix,
        extract_inline_tool_calls,
    )

    # 1. Balanced Pythonic stripper on nested parens and escaped quotes
    nested_call = (
        'Got it, thank you. notify_occupants(purpose="Pipe burst (garage)")'
    )
    for fn in (extract_inline_tool_calls, extract_completed_inline_tool_prefix):
        stripped, notif, end_req = fn(nested_call)
        assert stripped.strip() == "Got it, thank you."
        assert notif is not None
        assert notif.purpose == "Pipe burst (garage)"
        assert end_req is False

    quoted_call = (
        'notify_occupants(purpose="Said \\"hello\\" (side gate)") One moment.'
    )
    q_stripped, q_notif, q_end = extract_inline_tool_calls(quoted_call)
    assert q_stripped == "One moment."
    assert q_notif is not None
    assert "side gate" in q_notif.purpose
    assert q_end is False

    # 2. Verbal notification claim: urgent/let-me phrases vs strict negations
    assert detect_verbal_notification_claim("Understood, alerting them now.")
    assert detect_verbal_notification_claim("Let me alert them.")
    assert detect_verbal_notification_claim("I'm going to let them know right away.")
    assert not detect_verbal_notification_claim("I'm not letting them know.")
    assert not detect_verbal_notification_claim("I won't notify them.")
    assert not detect_verbal_notification_claim("I can't alert them.")
    assert not detect_verbal_notification_claim("I'll let you know.")

    # 3. LeadingSilenceTrimmer: max_trim_frames=0 passthrough and odd-byte splits
    silence_frame = struct.pack("<480h", *([1, -1] * 240))
    speech_frame = struct.pack("<480h", *([1000, -1000] * 240))
    t0 = LeadingSilenceTrimmer(max_trim_frames=0)
    assert t0.push(silence_frame * 2) == silence_frame * 2
    assert t0.flush() == b""

    t_odd = LeadingSilenceTrimmer()
    combined = silence_frame * 3 + speech_frame
    emitted = t_odd.push(combined[:1501]) + t_odd.push(combined[1501:]) + t_odd.flush()
    assert emitted == silence_frame + speech_frame
    assert len(emitted) % FRAME_BYTES_24K == 0

    # 4. Native speak-first preamble + tool_calls runs Step 2 and keeps tool_calls + role="tool"
    def _native_preamble_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x08\x00" * 960)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            if body["messages"][-1].get("role") == "tool":
                sse2 = (
                    b'data: {"choices":[{"delta":{"content":"I let them know about the parcel."}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse2
                )
            sse1 = (
                b'data: {"choices":[{"delta":{"content":"Got it, thank you."}}]}\n\n'
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"notify_occupants","arguments":"{\\"purpose\\":\\"Parcel delivery\\"}"}}]}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse1
            )
        raise AssertionError(f"Unexpected URL: {req.url}")

    async def _run_native_preamble() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_native_preamble_handler),
        )
        ctx = LoomSessionContext(session_id="sess-native-preamble")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="Parcel delivery for you.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert res.notification is not None
        assert res.assistant_reply == "Got it, thank you. I let them know about the parcel."
        assert ctx.messages[2]["role"] == "assistant"
        assert ctx.messages[2]["content"] == "Got it, thank you."
        assert ctx.messages[2].get("tool_calls")
        assert ctx.messages[3]["role"] == "tool"
        assert ctx.messages[4] == {
            "role": "assistant",
            "content": "I let them know about the parcel.",
        }
        await engine.aclose()

    asyncio.run(_run_native_preamble())

    # 5. Barge-in during Step 2 in preserve_inline_kv mode closes trailing [Tool result: user msg
    raw_inline = '{"name":"notify_occupants","purpose":"Parcel"}'
    cancel_flag = False
    seen_turn2_msgs: list[dict[str, object]] = []

    def _barge_step2_handler(req: httpx.Request) -> httpx.Response:
        nonlocal cancel_flag
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x08\x00" * 960)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            msgs = body["messages"]
            if len(msgs) == 2:
                sse1 = f"data: {json.dumps({'choices': [{'delta': {'content': raw_inline}}]})}\n\ndata: [DONE]\n\n"
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse1.encode()
                )
            if str(msgs[-1].get("content") or "").startswith("[Tool result:"):
                cancel_flag = True
                sse2 = (
                    b'data: {"choices":[{"delta":{"content":"Letting them know."}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse2
                )
            seen_turn2_msgs.extend(msgs)
            sse3 = (
                b'data: {"choices":[{"delta":{"content":"Sure, happy to help."}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse3
            )
        raise AssertionError(f"Unexpected URL: {req.url}")

    async def _run_barge_step2() -> None:
        nonlocal cancel_flag
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_barge_step2_handler),
        )
        ctx = LoomSessionContext(session_id="sess-barge-kv-s2")
        res1 = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="Parcel delivery.",
            generation_id=1,
            is_cancelled=lambda: cancel_flag,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert res1.barge_in_rolled_back is True
        assert ctx.messages[-1] == {
            "role": "assistant",
            "content": "[notified; reply interrupted]",
        }
        cancel_flag = False
        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="Where should I leave it?",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert seen_turn2_msgs[-2] == {
            "role": "assistant",
            "content": "[notified; reply interrupted]",
        }
        assert seen_turn2_msgs[-1]["role"] == "user"
        assert "[Tool result:" not in str(seen_turn2_msgs[-1]["content"])
        await engine.aclose()

    asyncio.run(_run_barge_step2())
