from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from home_voice_agent.main import create_app
from home_voice_agent.rocm_engine import RocmConversationEngine, RocmSessionContext
from home_voice_agent.rocm_lock import (
    RocmProvenanceError,
    load_rocm_lock,
    verify_live_rocm_models,
)
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
ROCM_LOCK_PATH = REPO_ROOT / "locks" / "rocm-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def test_rocm_lockfile_loads_and_verifies_live_rocm_provenance_fail_closed() -> None:
    lock = load_rocm_lock(ROCM_LOCK_PATH)
    assert lock.runtime.engine == "rocm"
    assert set(lock.slots.keys()) == {"stt", "llm_vision", "tts"}
    assert lock.slots["stt"].model_id == "ibm-granite/granite-speech-5.0-470m-turboctc"
    assert lock.slots["llm_vision"].model_id == "google/gemma-4-E4B-it"
    assert lock.slots["tts"].model_id == "Qwen/Qwen3-TTS-12Hz-0.6B"

    valid_speech = {
        "object": "list",
        "data": [
            {
                "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                "rocm": {
                    "kind": "recognition",
                    "runtime": "pytorch_rocm",
                    "registration": "ready",
                },
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-0.6B",
                "rocm": {
                    "kind": "speech",
                    "runtime": "pytorch_rocm",
                    "registration": "ready",
                    "hip_graphs_captured": True,
                    "streaming_chunk_frames": 8,
                },
            },
        ],
    }
    valid_llm = {
        "object": "list",
        "data": [
            {
                "id": "gemma-4-E4B-it-Q4_K_M.gguf",
                "owned_by": "llamacpp",
                "meta": {"vocab_type": 2},
            }
        ],
    }

    verified = verify_live_rocm_models(
        lock,
        speech_models_payload=valid_speech,
        llm_models_payload=valid_llm,
    )
    assert verified["ok"] is True
    assert verified["engine"] == "rocm"
    assert verified["verified_slots"] == ["llm_vision", "stt", "tts"]

    # Missing rocm provenance block on speech server -> fail closed!
    bad_speech = {
        "data": [
            {"id": "ibm-granite/granite-speech-5.0-470m-turboctc"},
            {"id": "Qwen/Qwen3-TTS-12Hz-0.6B"},
        ]
    }
    with pytest.raises(RocmProvenanceError, match="rocm"):
        verify_live_rocm_models(
            lock,
            speech_models_payload=bad_speech,
            llm_models_payload=valid_llm,
        )

    # Missing captured HIP graphs on TTS slot -> fail closed!
    no_hip_speech = {
        "data": [
            valid_speech["data"][0],
            {
                "id": "Qwen/Qwen3-TTS-12Hz-0.6B",
                "rocm": {
                    "kind": "speech",
                    "runtime": "pytorch_rocm",
                    "registration": "ready",
                    "hip_graphs_captured": False,
                },
            },
        ]
    }
    with pytest.raises(RocmProvenanceError, match="HIP graphs"):
        verify_live_rocm_models(
            lock,
            speech_models_payload=no_hip_speech,
            llm_models_payload=valid_llm,
        )


def test_rocm_refresh_visual_summary_uses_aux_slot_and_falls_back_on_single_slot_server() -> None:
    seen_slots: list[int] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_slots.append(int(body["id_slot"]))
        if body["id_slot"] == 1:
            return httpx.Response(400, json={"error": "invalid slot id"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "SCENE: Clear porch."}}]
            },
        )

    async def _run() -> None:
        cfg = Settings(inference_backend="rocm", rocm_lock_path=ROCM_LOCK_PATH)
        engine = RocmConversationEngine(
            settings=cfg,
            lock=load_rocm_lock(ROCM_LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = RocmSessionContext(session_id="aux-slot-test")
        note = await engine.refresh_visual_summary(ctx=ctx, snapshot_jpeg=b"\xff\xd8\xff\xe0img")
        assert note == "SCENE: Clear porch."
        assert seen_slots == [1, -1]
        await engine.aclose()

    asyncio.run(_run())


def test_rocm_conversation_engine_pins_slot_kv_cache_streams_2step_tools_and_omits_loom_headers() -> (
    None
):
    seen_chat_requests: list[tuple[dict[str, str], dict[str, Any]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/audio/transcriptions":
            return httpx.Response(
                200,
                json={"text": "This is Alex with FedEx, I need a signature for a parcel."},
            )
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 3840)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            seen_chat_requests.append((dict(req.headers), body))
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"role": "assistant", "content": "SCENE: Sunny porch."}}
                        ],
                        "timings": {"cache_n": 0, "prompt_n": 580},
                    },
                )
            last_msg = body["messages"][-1]
            if last_msg["role"] == "user":
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_r1","function":{"name":"notify_occupants","arguments":'
                    + json.dumps(
                        json.dumps(
                            {
                                "visitor_name": "Alex",
                                "affiliation": "FedEx",
                                "purpose": "Signature required parcel",
                                "announcement": "Alex with FedEx is at the front door.",
                            }
                        )
                    )
                    + "}}]}}]}\n\n"
                    'data: {"choices":[],"timings":{"cache_n":1820,"predicted_per_second":54.5}}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            # Verify llama.cpp Jinja compatibility: assistant tool_call turn has content="" (not null)
            assistant_tool_msg = body["messages"][-2]
            assert assistant_tool_msg["role"] == "assistant"
            assert assistant_tool_msg["content"] == ""
            sse2 = (
                b'data: {"choices":[{"delta":{"content":"Thanks Alex, I let them know right away. Nice sunny afternoon out there!"}}]}\n\n'
                b'data: {"choices":[],"timings":{"cache_n":1910,"predicted_per_second":55.2}}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse2)
        raise AssertionError(f"Unexpected request: {req.url}")

    async def _run() -> None:
        cfg = Settings(
            inference_backend="rocm",
            rocm_lock_path=ROCM_LOCK_PATH,
            rocm_llm_slot_id=0,
        )
        lock = load_rocm_lock(ROCM_LOCK_PATH)
        engine = RocmConversationEngine(
            settings=cfg,
            lock=lock,
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = RocmSessionContext(
            session_id="rocm-sess-1",
            environment_context="Local time: Sunday, 2:00 PM (afternoon). Outdoor weather: sunny, 68°F.",
        )
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=b"\xff\xd8\xff\xe0img")
        assert ctx.visual_summary == "SCENE: Sunny porch."

        pcm_chunks: list[bytes] = []
        notified: list[str] = []
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x08\x00" * 3200,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda chunk, _g: pcm_chunks.append(chunk),
            on_notification=lambda n: notified.append(n.format_summary()),
        )
        assert notified == ["Alex / FedEx: Signature required parcel"]
        assert "Thanks Alex" in res.assistant_reply
        assert res.kv_attached_tokens == 1910
        assert pcm_chunks

        for headers, body in seen_chat_requests:
            assert "x-loom-session" not in {k.lower() for k in headers}
            assert body["id_slot"] == 0
            assert body["cache_prompt"] is True
            assert "max_tokens" in body

        await engine.aclose()

    asyncio.run(_run())


def test_app_readyz_supports_first_class_rocm_inference_backend() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "127.0.0.1" and req.url.port == 13330 and req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                            "rocm": {
                                "kind": "recognition",
                                "runtime": "pytorch_rocm",
                                "registration": "ready",
                            },
                        },
                        {
                            "id": "Qwen/Qwen3-TTS-12Hz-0.6B",
                            "rocm": {
                                "kind": "speech",
                                "runtime": "pytorch_rocm",
                                "registration": "ready",
                                "hip_graphs_captured": True,
                                "streaming_chunk_frames": 8,
                            },
                        },
                    ]
                },
            )
        if req.url.host == "127.0.0.1" and req.url.port == 13331 and req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "gemma-4-E4B-it-Q4_K_M.gguf", "owned_by": "llamacpp"}]},
            )
        return httpx.Response(503, json={"error": "down"})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=True,
            inference_backend="rocm",
            rocm_lock_path=ROCM_LOCK_PATH,
            rocm_speech_url="http://127.0.0.1:13330",
            rocm_llm_url="http://127.0.0.1:13331",
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(_handler))
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                r = await client.get("/readyz")
                assert r.status_code == 200
                payload = r.json()
                assert payload["ok"] is True
                assert payload["rocm"]["engine"] == "rocm"
                assert payload["rocm"]["verified_slots"] == ["llm_vision", "stt", "tts"]
        finally:
            await app.state.aec_pool.close()

    asyncio.run(_run())


def test_rocm_readyz_fails_closed_when_down() -> None:
    async def _run() -> None:
        cfg = Settings(
            passive_mode=True,
            inference_backend="rocm",
            rocm_lock_path=ROCM_LOCK_PATH,
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        app = create_app(
            settings=cfg,
            http_transport=httpx.MockTransport(lambda _r: httpx.Response(503)),
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                r = await client.get("/readyz")
                assert r.status_code == 503
                body = r.json()
                assert body["ok"] is False
                assert body["inference_backend"] == "rocm"
        finally:
            await app.state.aec_pool.close()

    asyncio.run(_run())
