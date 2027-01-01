from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import struct
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from home_voice_agent.loom_engine import (
    MAX_STT_BYTES_16K,
    LoomConversationEngine,
    LoomSessionContext,
    _encode_wav_bytes_16k,
)
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import trim_audio_for_llm_pcm16_16k
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


def _sse_bytes(events: list[dict[str, object]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _sample_pcm16(frames: int = 800) -> bytes:
    return b"".join(
        int((i % 200) - 100).to_bytes(2, byteorder="little", signed=True) for i in range(frames)
    )


def _decode_wav(wav_bytes: bytes) -> tuple[int, int, int, bytes]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return (
            wf.getnchannels(),
            wf.getsampwidth(),
            wf.getframerate(),
            wf.readframes(wf.getnframes()),
        )


def test_default_settings_audio_input_disabled() -> None:
    cfg = Settings(loom_lock_path=LOCK_PATH)
    assert cfg.loom_audio_input_enabled is False


def test_audio_input_enabled_env_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOM_AUDIO_INPUT_ENABLED", "true")
    cfg = Settings(loom_lock_path=LOCK_PATH)
    assert cfg.loom_audio_input_enabled is True


def test_encode_wav_bytes_16k_bounds_and_format() -> None:
    oversized_pcm = b"\x01\x02" * (MAX_STT_BYTES_16K // 2 + 1024)
    wav_bytes = _encode_wav_bytes_16k(oversized_pcm)
    channels, sampwidth, framerate, frames = _decode_wav(wav_bytes)
    assert channels == 1
    assert sampwidth == 2
    assert framerate == 16000
    assert len(frames) == MAX_STT_BYTES_16K
    assert frames == oversized_pcm[:MAX_STT_BYTES_16K]


def test_encode_wav_bytes_16k_truncates_odd_length_pcm16() -> None:
    odd_pcm = _sample_pcm16(10) + b"\x7f"
    assert len(odd_pcm) == 21
    wav_bytes = _encode_wav_bytes_16k(odd_pcm)
    channels, sampwidth, framerate, frames = _decode_wav(wav_bytes)
    assert (channels, sampwidth, framerate) == (1, 2, 16000)
    assert len(frames) == 20
    assert frames == odd_pcm[:20]


def test_audio_input_on_omits_part_for_one_byte_pcm16() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Short blip."})
        if request.url.path == "/v1/chat/completions":
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Hello."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-one-byte")
        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x01",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert seen_bodies[0]["messages"][-1]["content"] == "Short blip."
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_off_never_calls_wav_encoder() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hi there."})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Hello!"}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=False)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-off-no-encode")
        with patch(
            "home_voice_agent.loom_engine._build_audio_input_part",
            side_effect=AssertionError("must not build input_audio part when disabled"),
        ):
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=_sample_pcm16(800),
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_off_emits_plain_string_user_message() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Delivery for unit four."})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [{"choices": [{"delta": {"content": "Thanks, I will notify them."}}]}]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 1200)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=False)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-audio-off")
        result = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=_sample_pcm16(1600),
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert result.visitor_transcript == "Delivery for unit four."
        assert result.assistant_reply == "Thanks, I will notify them."
        assert len(seen_bodies) == 1
        user_msg = seen_bodies[0]["messages"][-1]
        assert user_msg["role"] == "user"
        assert isinstance(user_msg["content"], str)
        assert user_msg["content"] == "Delivery for unit four."
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_on_emits_valid_multimodal_wav_part_and_text() -> None:
    seen_bodies: list[dict[str, Any]] = []
    pcm = _sample_pcm16(2400)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hi, leaving a parcel at the door."})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Thank you very much."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 1200)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-audio-on")
        result = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=pcm,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert result.assistant_reply == "Thank you very much."
        assert len(seen_bodies) == 1
        user_msg = seen_bodies[0]["messages"][-1]
        assert user_msg["role"] == "user"
        parts = user_msg["content"]
        assert isinstance(parts, list)
        assert len(parts) == 1
        audio_part = parts[0]
        assert audio_part["type"] == "input_audio"
        assert audio_part["input_audio"]["format"] == "wav"
        decoded_wav = base64.b64decode(audio_part["input_audio"]["data"])
        channels, sampwidth, framerate, frames = _decode_wav(decoded_wav)
        assert (channels, sampwidth, framerate) == (1, 2, 16000)
        assert frames == pcm
        assert result.visitor_transcript == "Hi, leaving a parcel at the door."
        # After turn completion, history is compacted to plain text transcript.
        user_msgs = [m for m in ctx.messages if m["role"] == "user"]
        assert user_msgs == [{"role": "user", "content": "Hi, leaving a parcel at the door."}]
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_on_preserves_prior_user_text_on_alternation_merge() -> None:
    seen_bodies: list[dict[str, Any]] = []
    pcm = _sample_pcm16(800)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Second attempt here."})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Got it."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 1200)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(
            session_id="sess-audio-merge",
            messages=[
                {"role": "system", "content": "System prompt."},
                {"role": "user", "content": "First failed line."},
            ],
        )
        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=pcm,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        user_msgs = [m for m in seen_bodies[0]["messages"] if m["role"] == "user"]
        assert len(user_msgs) == 1
        parts = user_msgs[0]["content"]
        assert isinstance(parts, list)
        assert len(parts) == 2
        assert parts[0]["type"] == "input_audio"
        assert parts[1] == {
            "type": "text",
            "text": "First failed line.",
        }
        assert ctx.messages[1] == {
            "role": "user",
            "content": "First failed line.\nSecond attempt here.",
        }
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_on_stays_plain_text_for_override_or_empty_pcm() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Okay."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 1200)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx1 = LoomSessionContext(session_id="sess-override")
        await engine.run_visitor_turn(
            ctx=ctx1,
            pcm16_16k=_sample_pcm16(800),
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
            override_visitor_text="Typed override message.",
        )
        assert seen_bodies[0]["messages"][-1]["content"] == "Typed override message."

        ctx2 = LoomSessionContext(session_id="sess-empty-pcm")
        await engine.run_visitor_turn(
            ctx=ctx2,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
            precomputed_transcript=("Precomputed text only.", 0.05),
        )
        assert seen_bodies[1]["messages"][-1]["content"] == "Precomputed text only."
        await engine.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize("status_code", [400, 422])
def test_audio_input_http_400_422_falls_back_to_plain_text_and_completes_turn(
    status_code: int, caplog: pytest.LogCaptureFixture
) -> None:
    seen_bodies: list[dict[str, Any]] = []
    chat_attempts = 0
    pcm = _sample_pcm16(1600)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_attempts
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hi, Alex with parcel delivery."})
        if request.url.path == "/v1/chat/completions":
            chat_attempts += 1
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            if chat_attempts == 1:
                return httpx.Response(
                    status_code,
                    json={"error": {"message": "input_audio content part not supported"}},
                )
            sse = _sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "Thanks Alex, I am notifying the household now.",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "function": {
                                                "name": "notify_occupants",
                                                "arguments": json.dumps(
                                                    {
                                                        "visitor_name": "Alex",
                                                        "affiliation": "Parcel Co",
                                                        "purpose": "Parcel delivery",
                                                        "announcement": "Parcel delivery at front door.",
                                                    }
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                ]
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-loom-checkpoint": "ckpt-retry"},
                content=sse,
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 1200)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(
            session_id=f"sess-fallback-{status_code}",
            loom_checkpoint="ckpt-prev",
            messages=[
                {"role": "system", "content": "System prompt."},
                {"role": "user", "content": "Earlier line."},
            ],
        )
        with caplog.at_level(logging.WARNING, logger="home_voice_agent.loom_engine"):
            result = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=pcm,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        assert chat_attempts == 2
        assert isinstance(seen_bodies[0]["messages"][-1]["content"], list)
        assert seen_bodies[0]["messages"][-1]["content"][0]["type"] == "input_audio"
        assert seen_bodies[1]["messages"][-1]["content"] == (
            "Earlier line.\nHi, Alex with parcel delivery."
        )
        assert result.assistant_reply == "Thanks Alex, I am notifying the household now."
        assert result.notification is not None
        assert result.notification.visitor_name == "Alex"
        assert ctx.loom_checkpoint == "ckpt-retry"
        assert any(
            f"HTTP {status_code}" in rec.message and "input_audio" in rec.message
            for rec in caplog.records
        )
        # History stores the plain text fallback without the rejected base64 WAV blob.
        user_msgs = [m for m in ctx.messages if m["role"] == "user"]
        assert user_msgs == [
            {"role": "user", "content": "Earlier line.\nHi, Alex with parcel delivery."}
        ]
        assert not any(isinstance(m.get("content"), list) for m in ctx.messages)
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_http_500_is_not_swallowed_and_restores_prior_messages() -> None:
    chat_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_attempts
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hello there."})
        if request.url.path == "/v1/chat/completions":
            chat_attempts += 1
            return httpx.Response(500, json={"error": {"message": "Internal server error"}})
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        prior_messages = [{"role": "system", "content": "System prompt."}]
        ctx = LoomSessionContext(
            session_id="sess-500",
            loom_checkpoint="ckpt-orig",
            messages=list(prior_messages),
        )
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=_sample_pcm16(800),
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        assert exc_info.value.response.status_code == 500
        assert chat_attempts == 1
        assert ctx.messages == prior_messages
        assert ctx.loom_checkpoint == "ckpt-orig"
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_http_500_restores_pending_and_interrupted_notes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hello."})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(500, json={"error": {"message": "boom"}})
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(
            session_id="sess-500-notes",
            loom_checkpoint="ckpt-orig",
            pending_camera_note="Visitor holding box.",
            interrupted_assistant_note="Interrupted greeting.",
            interrupted_user_text="Earlier partial.",
            messages=[{"role": "system", "content": "System prompt."}],
        )
        with pytest.raises(httpx.HTTPStatusError):
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=_sample_pcm16(800),
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        assert ctx.pending_camera_note == "Visitor holding box."
        assert ctx.interrupted_assistant_note == "Interrupted greeting."
        assert ctx.interrupted_user_text == "Earlier partial."
        assert ctx.loom_checkpoint == "ckpt-orig"
        await engine.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize("status_code", [400, 422])
def test_audio_input_tts_400_422_before_chunk_1_does_not_retry_llm(status_code: int) -> None:
    chat_attempts = 0
    tts_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_attempts, tts_attempts
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Package here."})
        if request.url.path == "/v1/chat/completions":
            chat_attempts += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Thanks so much."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            tts_attempts += 1
            return httpx.Response(status_code, json={"error": {"message": "bad tts request"}})
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id=f"sess-tts-err-{status_code}")
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=_sample_pcm16(800),
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        assert exc_info.value.response.status_code == status_code
        assert chat_attempts == 1
        assert tts_attempts == 1
        await engine.aclose()

    asyncio.run(_run())


def test_audio_input_fallback_appends_user_msg_when_prior_role_is_system() -> None:
    seen_bodies: list[dict[str, Any]] = []
    chat_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_attempts
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Fresh turn."})
        if request.url.path == "/v1/chat/completions":
            chat_attempts += 1
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            if chat_attempts == 1:
                return httpx.Response(400, json={"error": {"message": "no input_audio"}})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Got it."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(
            session_id="sess-append-fallback",
            messages=[{"role": "system", "content": "System prompt."}],
        )
        result = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=_sample_pcm16(800),
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert chat_attempts == 2
        assert result.assistant_reply == "Got it."
        assert seen_bodies[1]["messages"] == [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": "Fresh turn."},
        ]
        assert ctx.messages[:2] == seen_bodies[1]["messages"]
        await engine.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize("guard", ["spoken_clauses", "tool_boundary", "notified_occupants"])
def test_audio_input_fallback_refuses_retry_after_side_effects(guard: str) -> None:
    chat_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hello."})
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        nonlocal chat_attempts
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id=f"sess-guard-{guard}")

        async def fake_stream(**kwargs: Any) -> Any:
            nonlocal chat_attempts
            chat_attempts += 1
            if guard == "spoken_clauses":
                kwargs["spoken_clauses"].append("Already spoke a clause.")
            elif guard == "tool_boundary":
                kwargs["tool_boundary_state"]["entered"] = True
            elif guard == "notified_occupants":
                kwargs["ctx"].notified_occupants = True
            req = httpx.Request("POST", "http://127.0.0.1:13321/v1/chat/completions")
            resp = httpx.Response(400, request=req, json={"error": {"message": "bad"}})
            raise httpx.HTTPStatusError("400", request=req, response=resp)

        with (
            patch.object(engine, "_stream_llm_and_tts", side_effect=fake_stream),
            pytest.raises(httpx.HTTPStatusError),
        ):
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=_sample_pcm16(800),
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        assert chat_attempts == 1
        await engine.aclose()

    asyncio.run(_run())


def _tone_pcm16_16k(duration_ms: int, *, amplitude: int = 0, freq_hz: float = 440.0) -> bytes:
    num_samples = int(duration_ms) * 16
    if amplitude <= 0:
        return b"\x00\x00" * num_samples
    samples = [
        round(amplitude * math.sin(2.0 * math.pi * freq_hz * i / 16000.0))
        for i in range(num_samples)
    ]
    return struct.pack(f"<{num_samples}h", *samples)


def test_default_settings_audio_trim_silence_enabled() -> None:
    cfg = Settings(loom_lock_path=LOCK_PATH)
    assert cfg.loom_audio_trim_silence is True


def test_audio_trim_silence_env_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOM_AUDIO_TRIM_SILENCE", "false")
    cfg = Settings(loom_lock_path=LOCK_PATH)
    assert cfg.loom_audio_trim_silence is False


def test_trim_audio_5s_clip_with_1800ms_speech_burst() -> None:
    # 5.0 s clip: 1.6 s silence + 1.8 s speech burst + 1.6 s silence
    lead_silence = _tone_pcm16_16k(1600, amplitude=0)
    speech = _tone_pcm16_16k(1800, amplitude=6000)
    trail_silence = _tone_pcm16_16k(1600, amplitude=0)
    pcm = lead_silence + speech + trail_silence

    trimmed = trim_audio_for_llm_pcm16_16k(pcm, enabled=True, pad_ms=200, min_duration_ms=500)
    orig_ms = len(pcm) // 32
    trimmed_ms = len(trimmed) // 32
    assert orig_ms == 5000
    # Snaps pure silence padding cleanly back to the 2000 ms Loom audio-token bucket cliff.
    assert trimmed_ms == 2000
    assert trimmed == pcm[1500 * 32 : 3500 * 32]
    # Audio token reduction at 25 tok/s: 125 -> 50 tokens (-60.0%)
    orig_tokens = orig_ms * 25 / 1000
    trimmed_tokens = trimmed_ms * 25 / 1000
    assert orig_tokens == 125.0
    assert trimmed_tokens == 50.0
    reduction = (len(pcm) - len(trimmed)) / len(pcm)
    assert math.isclose(reduction, 0.60, abs_tol=1e-6)

    # When snap_bucket_ms=0, raw pad_ms=200 is preserved verbatim (2200 ms).
    unsnapped = trim_audio_for_llm_pcm16_16k(
        pcm, enabled=True, pad_ms=200, min_duration_ms=500, snap_bucket_ms=0
    )
    assert len(unsnapped) // 32 == 2200

    # Active speech longer than 2000 ms must never be truncated.
    long_pcm = (
        _tone_pcm16_16k(500, amplitude=0)
        + _tone_pcm16_16k(2200, amplitude=6000)
        + _tone_pcm16_16k(500, amplitude=0)
    )
    long_trimmed = trim_audio_for_llm_pcm16_16k(long_pcm, enabled=True, pad_ms=100)
    assert len(long_trimmed) // 32 == 2400


def test_trim_audio_preserves_silence_and_quiet_ambient() -> None:
    pure_silence = _tone_pcm16_16k(3000, amplitude=0)
    assert trim_audio_for_llm_pcm16_16k(pure_silence) == pure_silence

    # Amplitude 200 -> RMS ~ 141 / 32768 = 0.0043 < 0.008 threshold
    quiet_ambient = _tone_pcm16_16k(3000, amplitude=200)
    assert trim_audio_for_llm_pcm16_16k(quiet_ambient, rms_threshold=0.008) == quiet_ambient
    assert len(trim_audio_for_llm_pcm16_16k(quiet_ambient, rms_threshold=0.008)) == len(
        quiet_ambient
    )


def test_trim_audio_disabled_returns_exact_unmodified_bytes() -> None:
    pcm = (
        _tone_pcm16_16k(1600, amplitude=0)
        + _tone_pcm16_16k(1800, amplitude=6000)
        + _tone_pcm16_16k(1600, amplitude=0)
    )
    assert trim_audio_for_llm_pcm16_16k(pcm, enabled=False) == pcm
    # Also preserves odd-length or 1-byte buffers verbatim when disabled.
    odd_pcm = pcm + b"\x7f"
    assert trim_audio_for_llm_pcm16_16k(odd_pcm, enabled=False) == odd_pcm
    assert trim_audio_for_llm_pcm16_16k(b"\x01", enabled=False) == b"\x01"
    assert trim_audio_for_llm_pcm16_16k(b"\x01", enabled=True) == b"\x01"


def test_trim_audio_preserves_short_clip_under_min_duration() -> None:
    short_clip = (
        _tone_pcm16_16k(100, amplitude=0)
        + _tone_pcm16_16k(100, amplitude=6000)
        + _tone_pcm16_16k(100, amplitude=0)
    )
    assert len(short_clip) // 32 == 300
    assert trim_audio_for_llm_pcm16_16k(short_clip, min_duration_ms=500) == short_clip


def test_trim_audio_expands_short_speech_burst_to_min_duration() -> None:
    # Frame-aligned 100 ms burst (940..1040 ms) with pad_ms=200 -> 500 ms exact
    centered = (
        _tone_pcm16_16k(940, amplitude=0)
        + _tone_pcm16_16k(100, amplitude=6000)
        + _tone_pcm16_16k(960, amplitude=0)
    )
    trimmed_default = trim_audio_for_llm_pcm16_16k(centered, pad_ms=200, min_duration_ms=500)
    assert len(trimmed_default) // 32 == 500
    assert trimmed_default == centered[740 * 32 : 1240 * 32]

    # Same 100 ms burst with pad_ms=0 -> symmetric expansion to 500 ms
    trimmed_expanded = trim_audio_for_llm_pcm16_16k(centered, pad_ms=0, min_duration_ms=500)
    assert len(trimmed_expanded) // 32 == 500
    assert trimmed_expanded == centered[740 * 32 : 1240 * 32]

    # Burst at start (0..100 ms) clamped to [0, 500 ms]
    at_start = _tone_pcm16_16k(100, amplitude=6000) + _tone_pcm16_16k(1900, amplitude=0)
    trimmed_start = trim_audio_for_llm_pcm16_16k(at_start, pad_ms=0, min_duration_ms=500)
    assert len(trimmed_start) // 32 == 500
    assert trimmed_start == at_start[: 500 * 32]

    # Burst at end (1900..2000 ms) clamped to [1500, 2000 ms]
    at_end = _tone_pcm16_16k(1900, amplitude=0) + _tone_pcm16_16k(100, amplitude=6000)
    trimmed_end = trim_audio_for_llm_pcm16_16k(at_end, pad_ms=0, min_duration_ms=500)
    assert len(trimmed_end) // 32 == 500
    assert trimmed_end == at_end[1500 * 32 :]


@pytest.mark.parametrize("trim_enabled", [True, False])
def test_loom_engine_respects_loom_audio_trim_silence(trim_enabled: bool) -> None:
    seen_bodies: list[dict[str, Any]] = []
    pcm = (
        _tone_pcm16_16k(1600, amplitude=0)
        + _tone_pcm16_16k(1800, amplitude=6000)
        + _tone_pcm16_16k(1600, amplitude=0)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Package at the porch."})
        if request.url.path == "/v1/chat/completions":
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Thanks!"}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(
            loom_lock_path=LOCK_PATH,
            loom_audio_input_enabled=True,
            loom_audio_trim_silence=trim_enabled,
        )
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id=f"sess-trim-{trim_enabled}")
        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=pcm,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        audio_part = seen_bodies[0]["messages"][-1]["content"][0]
        assert audio_part["type"] == "input_audio"
        decoded_wav = base64.b64decode(audio_part["input_audio"]["data"])
        channels, sampwidth, framerate, frames = _decode_wav(decoded_wav)
        assert (channels, sampwidth, framerate) == (1, 2, 16000)
        if trim_enabled:
            assert frames == pcm[1500 * 32 : 3500 * 32]
            assert len(frames) // 32 == 2000
        else:
            assert frames == pcm
            assert len(frames) // 32 == 5000
        await engine.aclose()

    asyncio.run(_run())


def test_loom_engine_audio_input_off_never_calls_trimmer() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hi."})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Hello."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(
            loom_lock_path=LOCK_PATH,
            loom_audio_input_enabled=False,
            loom_audio_trim_silence=True,
        )
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-off-no-trim")
        with patch(
            "home_voice_agent.loom_engine.trim_audio_for_llm_pcm16_16k",
            side_effect=AssertionError("must not call trimmer when audio input disabled"),
        ):
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=_tone_pcm16_16k(5000, amplitude=0),
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        await engine.aclose()

    asyncio.run(_run())


def test_prompt_preserves_spoken_first_ordering_and_bare_tool_leak_safety() -> None:
    """Ensure tightened system prompt keeps spoken-first ordering and bare tool names never speak."""
    from home_voice_agent.loom_text import sanitize_tts_text
    from home_voice_agent.prompts import build_system_prompt

    prompt = build_system_prompt(LoomSessionContext(session_id="sess-loop6-prompt"))
    low = prompt.lower()
    assert "spoken-first" in low
    assert "very first tokens" in low
    assert "notify_occupants" in low
    assert "end_session" in low
    # Bare trailing tool names must be stripped by sanitize_tts_text
    assert sanitize_tts_text("No thank you, we're not interested today. end_session") == (
        "No thank you, we're not interested today."
    )
    assert sanitize_tts_text("notify_occupants Got it, thank you.") == "Got it, thank you."
    assert sanitize_tts_text("I am letting them know now. stay_silent") == (
        "I am letting them know now."
    )


def test_nonblocking_stt_dispatches_llm_before_granite_completes() -> None:
    stt_started = asyncio.Event()
    release_stt = asyncio.Event()
    llm_started = asyncio.Event()
    seen_bodies: list[dict[str, Any]] = []
    transcripts: list[str] = []
    pcm = _tone_pcm16_16k(600, amplitude=6000)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            llm_started.set()
            return httpx.Response(
                200,
                headers={
                    "content-type": "text/event-stream",
                    "x-loom-checkpoint": "ckpt-audio-wav",
                },
                content=_sse_bytes([{"choices": [{"delta": {"content": "Got it, thanks!"}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )

        async def slow_transcribe(_pcm: bytes) -> tuple[str, float]:
            stt_started.set()
            await release_stt.wait()
            return "Hi, dropping off flowers.", 0.35

        ctx = LoomSessionContext(session_id="sess-nonblocking", loom_checkpoint="ckpt-vision")
        with patch.object(engine, "transcribe_pcm16_16k", side_effect=slow_transcribe):
            turn_task = asyncio.create_task(
                engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=pcm,
                    generation_id=1,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=lambda _chunk, _gen: None,
                    on_visitor_transcript=transcripts.append,
                )
            )
            await asyncio.wait_for(stt_started.wait(), timeout=2.0)
            # LLM MUST dispatch while Granite is still blocked on release_stt.
            await asyncio.wait_for(llm_started.wait(), timeout=2.0)
            assert not release_stt.is_set()
            assert transcripts == []
            user_parts = seen_bodies[0]["messages"][-1]["content"]
            assert isinstance(user_parts, list)
            assert len(user_parts) == 1
            assert user_parts[0]["type"] == "input_audio"

            release_stt.set()
            result = await asyncio.wait_for(turn_task, timeout=2.0)

        assert transcripts == ["Hi, dropping off flowers."]
        assert result.visitor_transcript == "Hi, dropping off flowers."
        assert math.isclose(result.stt_latency_seconds, 0.35, abs_tol=1e-6)
        assert result.assistant_reply == "Got it, thanks!"
        # Base64 input_audio part is replaced with plain text transcript after turn completion.
        user_msgs = [m for m in ctx.messages if m["role"] == "user"]
        assert user_msgs == [{"role": "user", "content": "Hi, dropping off flowers."}]
        assert not any(isinstance(m.get("content"), list) for m in ctx.messages)
        # Stale WAV-turn checkpoint must not remain attached after history compaction.
        assert ctx.loom_checkpoint == "ckpt-vision"
        await engine.aclose()

    asyncio.run(_run())


def test_nonblocking_stt_silence_guard_falls_back_and_returns_early_on_empty() -> None:
    chat_calls = 0
    stt_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, stt_calls
        if request.url.path == "/v1/audio/transcriptions":
            stt_calls += 1
            return httpx.Response(200, json={"text": ""})
        if request.url.path == "/v1/chat/completions":
            chat_calls += 1
            raise AssertionError("LLM must not be called on empty/silent audio")
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-silent-guard")
        pure_silence = _tone_pcm16_16k(1000, amplitude=0)
        result = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=pure_silence,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert stt_calls == 1
        assert chat_calls == 0
        assert result.visitor_transcript == ""
        assert result.assistant_reply == ""
        assert ctx.messages == []
        await engine.aclose()

    asyncio.run(_run())


def test_nonblocking_stt_cancellation_and_exception_drain_stt_task() -> None:
    pcm = _tone_pcm16_16k(600, amplitude=6000)

    async def _run_cancel() -> None:
        stt_cancelled = asyncio.Event()
        llm_started = asyncio.Event()
        stt_done = asyncio.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/chat/completions":
                llm_started.set()
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes([{"choices": [{"delta": {"content": "Hello."}}]}]),
                )
            if request.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x10\x00" * 400)
            raise AssertionError(f"Unexpected URL: {request.url}")

        async def blocked_transcribe(_pcm: bytes) -> tuple[str, float]:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stt_cancelled.set()
                raise
            finally:
                stt_done.set()
            return "", 0.0

        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(
            session_id="sess-cancel-stt",
            messages=[{"role": "system", "content": "System."}],
        )
        with patch.object(engine, "transcribe_pcm16_16k", side_effect=blocked_transcribe):
            task = asyncio.create_task(
                engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=pcm,
                    generation_id=1,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=lambda _chunk, _gen: None,
                )
            )
            await asyncio.wait_for(llm_started.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert stt_cancelled.is_set()
        assert stt_done.is_set()
        assert ctx.messages == [{"role": "system", "content": "System."}]
        await engine.aclose()

    async def _run_error() -> None:
        stt_cancelled = asyncio.Event()
        stt_done = asyncio.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(500, json={"error": {"message": "boom"}})
            raise AssertionError(f"Unexpected URL: {request.url}")

        async def blocked_transcribe(_pcm: bytes) -> tuple[str, float]:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stt_cancelled.set()
                raise
            finally:
                stt_done.set()
            return "", 0.0

        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(
            session_id="sess-err-stt",
            pending_camera_note="Visitor at door.",
            messages=[{"role": "system", "content": "System."}],
        )
        with (
            patch.object(engine, "transcribe_pcm16_16k", side_effect=blocked_transcribe),
            pytest.raises(httpx.HTTPStatusError),
        ):
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=pcm,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )
        assert stt_cancelled.is_set()
        assert stt_done.is_set()
        assert ctx.pending_camera_note == "Visitor at door."
        assert ctx.messages == [{"role": "system", "content": "System."}]
        await engine.aclose()

    asyncio.run(_run_cancel())
    asyncio.run(_run_error())


def test_nonblocking_stt_tool_call_uses_fallback_purpose_and_handles_stt_error() -> None:
    release_stt = asyncio.Event()
    fired_notifications: list[Any] = []
    pcm = _tone_pcm16_16k(600, amplitude=6000)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            sse = _sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "One moment, I will let them know.",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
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
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse,
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )

        async def failing_stt(_pcm: bytes) -> tuple[str, float]:
            await release_stt.wait()
            raise RuntimeError("granite down")

        ctx = LoomSessionContext(session_id="sess-notif-fallback")
        with patch.object(engine, "transcribe_pcm16_16k", side_effect=failing_stt):
            task = asyncio.create_task(
                engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=pcm,
                    generation_id=1,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=lambda _chunk, _gen: None,
                    on_notification=fired_notifications.append,
                )
            )
            await asyncio.sleep(0.05)
            # Tool fired while STT was still pending; clean non-empty fallback used.
            assert len(fired_notifications) == 1
            assert fired_notifications[0].purpose == "Front-door visitor"
            release_stt.set()
            result = await asyncio.wait_for(task, timeout=2.0)

        assert result.visitor_transcript == ""
        assert result.notification is not None
        assert result.notification.purpose == "Front-door visitor"
        # History compacts audio part even when STT failed.
        assert not any(isinstance(m.get("content"), list) for m in ctx.messages)
        user_msgs = [m for m in ctx.messages if m["role"] == "user"]
        assert user_msgs == [{"role": "user", "content": "[audio message]"}]
        await engine.aclose()

    asyncio.run(_run())


def test_nonblocking_stt_cancel_after_stream_completed_preserves_turn() -> None:
    stt_started = asyncio.Event()
    release_stt = asyncio.Event()
    transcript_callbacks: list[str] = []
    pcm = _tone_pcm16_16k(600, amplitude=6000)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Got it, thank you."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )

        async def slow_stt(_pcm: bytes) -> tuple[str, float]:
            stt_started.set()
            await release_stt.wait()
            return ("Hello there", 0.25)

        ctx = LoomSessionContext(session_id="sess-post-turn-cancel")
        cancelled = False
        with patch.object(engine, "transcribe_pcm16_16k", side_effect=slow_stt):
            task = asyncio.create_task(
                engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=pcm,
                    generation_id=1,
                    is_cancelled=lambda: cancelled,
                    on_tts_pcm24k=lambda _chunk, _gen: None,
                    on_visitor_transcript=transcript_callbacks.append,
                )
            )
            await asyncio.wait_for(stt_started.wait(), timeout=2.0)
            # Let LLM + TTS complete and enter post-turn _await_stt_audit wait.
            for _ in range(40):
                if any(m.get("role") == "assistant" for m in ctx.messages):
                    break
                await asyncio.sleep(0.01)
            assert any(m.get("role") == "assistant" for m in ctx.messages)
            cancelled = True
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert any(
            m.get("role") == "assistant" and m.get("content") == "Got it, thank you."
            for m in ctx.messages
        )
        assert ctx.interrupted_assistant_note == ""
        assert transcript_callbacks == []
        await engine.aclose()

    asyncio.run(_run())


def test_nonblocking_stt_fallback_post_tool_reply_uses_fallback_purpose() -> None:
    captured_transcripts: list[str] = []
    pcm = _tone_pcm16_16k(600, amplitude=6000)

    class _FallbackCapturingEngine(LoomConversationEngine):
        def _fallback_post_tool_reply(
            self,
            *,
            ctx: LoomSessionContext,
            visitor_transcript: str,
            notification: Any,
            end_requested: bool,
        ) -> str:
            captured_transcripts.append(visitor_transcript)
            return "Gracias, ya avise."

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            has_tool = any(m.get("role") == "tool" for m in body["messages"])
            if not has_tool:
                sse = _sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "function": {
                                                    "name": "notify_occupants",
                                                    "arguments": json.dumps(
                                                        {"purpose": "package delivery"}
                                                    ),
                                                },
                                            }
                                        ]
                                    }
                                }
                            ]
                        }
                    ]
                )
            else:
                sse = _sse_bytes([{"choices": [{"delta": {}}]}])
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse,
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = _FallbackCapturingEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )

        async def fast_stt(_pcm: bytes) -> tuple[str, float]:
            return ("Traigo un paquete", 0.01)

        ctx = LoomSessionContext(session_id="sess-fallback-purpose")
        with patch.object(engine, "transcribe_pcm16_16k", side_effect=fast_stt):
            result = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=pcm,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            )

        assert captured_transcripts == ["Traigo un paquete"]
        assert result.assistant_reply == "Gracias, ya avise."
        await engine.aclose()

    asyncio.run(_run())


def test_tool_call_boundary_flushes_pending_clause_before_stream_ends() -> None:
    tts_inputs: list[str] = []
    tts_started = asyncio.Event()
    pcm = _tone_pcm16_16k(600, amplitude=6000)

    class _DelayedToolSseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield (b'data: {"choices":[{"delta":{"content":"Thank you kindly."}}]}\n\n')
            yield (
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
                b'"function":{"name":"notify_occupants","arguments":"{\\"purpose\\":\\"delivery\\"}"}}]}}]}\n\n'
            )
            # Only close stream after TTS has already started from the tool-call flush!
            await asyncio.wait_for(tts_started.wait(), timeout=2.0)
            yield b"data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Got a package."})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if any(m.get("role") == "tool" for m in body["messages"]):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_bytes([{"choices": [{"delta": {}}]}]),
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_DelayedToolSseStream(),
            )
        if request.url.path == "/v1/audio/speech":
            req_body = json.loads(request.content.decode("utf-8"))
            tts_inputs.append(str(req_body.get("input") or ""))
            tts_started.set()
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-tc-flush")
        res = await asyncio.wait_for(
            engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=pcm,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
            ),
            timeout=4.0,
        )
        assert tts_inputs == ["Thank you kindly."]
        assert res.notification is not None
        await engine.aclose()

    asyncio.run(_run())
