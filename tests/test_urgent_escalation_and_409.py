from __future__ import annotations

import asyncio
import json
from pathlib import Path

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


def test_llm_stream_409_clears_checkpoint_and_retries_without_session_headers() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hello."})
        if request.url.path == "/v1/chat/completions":
            hdrs = {k.lower(): v for k, v in request.headers.items()}
            seen_headers.append(hdrs)
            if len(seen_headers) == 1:
                return httpx.Response(409, json={"error": "session conflict"})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Recovered cleanly."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> LoomSessionContext:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=False)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-409", loom_checkpoint="ckpt-old")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x00\x00" * 800,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert res.assistant_reply == "Recovered cleanly."
        await engine.aclose()
        return ctx

    ctx = asyncio.run(_run())
    assert len(seen_headers) == 2
    assert "x-loom-session" in seen_headers[0]
    assert seen_headers[0]["x-loom-checkpoint"] == "ckpt-old"
    assert "x-loom-session" not in seen_headers[1]
    assert "x-loom-checkpoint" not in seen_headers[1]
    assert ctx.loom_checkpoint == ""
