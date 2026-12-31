from __future__ import annotations

import asyncio
import contextlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from home_voice_agent.dsp import OUTPUT_SAMPLE_RATE, Pcm24kTempoFilter, pcm16_rms
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import (
    extract_inline_tone_cue,
    extract_ready_clause,
    sanitize_tts_instructions,
    sanitize_tts_text,
)
from home_voice_agent.main import create_app
from home_voice_agent.rocm_engine import RocmConversationEngine
from home_voice_agent.rocm_lock import load_rocm_lock
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
ROCM_LOCK_PATH = REPO_ROOT / "locks" / "rocm-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


class _FakeRtcPeer:
    def __init__(
        self,
        *,
        stream: str = "",
        request_inbound_audio: bool = True,
        speaker_queue: Any = None,
        **_kw: object,
    ) -> None:
        self.stream = stream
        self.request_inbound_audio = request_inbound_audio
        self.speaker_queue = speaker_queue
        self.has_inbound_audio = False
        self._healthy = False
        self._drain_task: asyncio.Task[None] | None = None

    @property
    def is_healthy(self) -> bool:
        return self._healthy

    async def start(self, _client: httpx.AsyncClient) -> None:
        self._healthy = True
        if self.speaker_queue is not None:

            async def _drain() -> None:
                async for _frame in self.speaker_queue.iter_pcm24k_frames():
                    pass

            self._drain_task = asyncio.create_task(_drain())

    async def iter_inbound_pcm16_16k(self):
        if False:
            yield b""

    async def aclose(self) -> None:
        self._healthy = False
        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._drain_task


def _make_sine_pcm24k(seconds: float = 1.0, freq_hz: float = 440.0, peak: int = 12000) -> bytes:
    total = int(OUTPUT_SAMPLE_RATE * seconds)
    samples = [
        round(peak * math.sin(2.0 * math.pi * freq_hz * i / OUTPUT_SAMPLE_RATE))
        for i in range(total)
    ]
    return struct.pack(f"<{total}h", *samples)


def test_extract_inline_tone_cue_and_sanitize_strip_tags() -> None:
    text, cue = extract_inline_tone_cue("[tone: warm and steady] Howdy there, welcome.")
    assert text == "Howdy there, welcome."
    assert cue == "warm and steady"

    # Case-insensitive and strips all tags
    text2, cue2 = extract_inline_tone_cue("[TONE: calm, firm] Please wait [Tone: extra] here.")
    assert text2 == "Please wait here."
    assert cue2 == "calm, firm"

    # Spanish accents and inverted punctuation are preserved while emojis are stripped
    es = sanitize_tts_text("[tone: friendly] ¡Buenas tardes! ¿En qué le puedo ayudar mañana? 👋")
    assert es == "¡Buenas tardes! ¿En qué le puedo ayudar mañana?"

    # Long tag truncated to 120 chars while stripping the entire tag from speech
    long_cue = "a" * 180
    text3, cue3 = extract_inline_tone_cue(f"[tone: {long_cue}] Hello.")
    assert text3 == "Hello."
    assert len(cue3) == 120

    # No tag leaves input untouched
    raw_plain = "Just a normal greeting."
    assert extract_inline_tone_cue(raw_plain) == (raw_plain, "")

    # sanitize_tts_text ALWAYS strips [tone: ...] so Kokoro/fallbacks never speak it aloud
    assert sanitize_tts_text("[tone: welcoming host] Good afternoon!") == "Good afternoon!"
    assert sanitize_tts_text("[TONE: brisk] Step back please.") == "Step back please."
    assert sanitize_tts_text(f"[tone: {long_cue}] Hi!") == "Hi!"

    # Nested single-level brackets are stripped cleanly as a single tag
    nested_text, nested_cue = extract_inline_tone_cue("[tone: warm [steady]] Welcome home.")
    assert nested_text == "Welcome home."
    assert nested_cue == "warm [steady]"
    assert sanitize_tts_text("[tone: warm [steady]] Welcome home.") == "Welcome home."

    # Unclosed [tone: at EOF is stripped when strip_unclosed=True and NEVER spoken aloud
    unclosed_text, unclosed_cue = extract_inline_tone_cue(
        "Right this way! [tone: warm and friendly",
        strip_unclosed=True,
    )
    assert unclosed_text == "Right this way!"
    assert unclosed_cue == "warm and friendly"
    assert sanitize_tts_text("Right this way! [tone: warm and friendly") == "Right this way!"
    assert sanitize_tts_text("Wait a moment [tone: calm [steady") == "Wait a moment"

    # Control tokens are stripped from instructions
    assert sanitize_tts_instructions("  Warm <|im_end|> and   <|im_start|>calm  ") == (
        "Warm and calm"
    )

    # Streaming clause splitter holds incomplete split [tone: ... tags at index 0
    assert extract_ready_clause("[to", is_first_clause=True) == (None, "[to")
    assert extract_ready_clause("[tone: warm and welcoming", is_first_clause=True) == (
        None,
        "[tone: warm and welcoming",
    )
    # Complete sentences strictly BEFORE an incomplete trailing tag / '[' emit immediately
    assert extract_ready_clause(
        "Hello there! [tone: warm",
        is_first_clause=True,
        first_clause_min_chars=5,
    ) == ("Hello there!", "[tone: warm")
    assert extract_ready_clause(
        "Hello there, welcome home today! How can I help you? [",
        is_first_clause=True,
    ) == ("Hello there, welcome home today!", "How can I help you? [")
    # Unclosed [tone: longer than 136 chars does not stall streaming forever
    overlong_unclosed = "Welcome to the front door today! [tone: " + ("x" * 160)
    emitted, _rem = extract_ready_clause(overlong_unclosed, is_first_clause=True)
    assert emitted == "Welcome to the front door today!"


def test_stream_tts_clause_instructions_override_fallback_and_kokoro_untouched() -> None:
    seen_payloads: list[dict[str, Any]] = []
    sine_1s = _make_sine_pcm24k(1.0)

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/audio/speech"
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, content=sine_1s)

    async def _run() -> None:
        # 1. Qwen3 with atempo=1.20: forwards override, falls back to default, applies atempo
        cfg_qwen = Settings(
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            loom_tts_model="Qwen/Qwen3-TTS-12Hz-1.7B",
            loom_tts_instructions="Default calm voice.",
            loom_tts_atempo=1.20,
        )
        engine_qwen = LoomConversationEngine(
            settings=cfg_qwen,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        chunks_override: list[bytes] = []
        assert await engine_qwen.stream_tts_clause(
            "[tone: leaked] Hello visitor.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: chunks_override.append(c),
            instructions_override="Speak warmly and briskly.",
        )
        pcm_override = b"".join(chunks_override)
        dur_override = (len(pcm_override) // 2) / OUTPUT_SAMPLE_RATE
        assert 0.78 <= dur_override <= 0.88
        assert pcm16_rms(pcm_override) > 1000.0
        assert seen_payloads[-1]["input"] == "Hello visitor."
        assert seen_payloads[-1]["instructions"] == "Speak warmly and briskly."

        # Fallback to loom_tts_instructions when override is None / whitespace
        chunks_fallback: list[bytes] = []
        assert await engine_qwen.stream_tts_clause(
            "One moment please.",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: chunks_fallback.append(c),
            instructions_override="   ",
        )
        assert seen_payloads[-1]["instructions"] == "Default calm voice."
        await engine_qwen.aclose()

        # 2. Kokoro with atempo=1.20: IPA wrapping preserved and NO atempo applied
        cfg_kokoro = Settings(
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            loom_tts_model="kokoro-v1.0",
            loom_tts_instructions="Default calm voice.",
            loom_tts_pronunciations={"Oak Street": "oʊk stɹiːt"},
            loom_tts_atempo=1.20,
        )
        engine_kokoro = LoomConversationEngine(
            settings=cfg_kokoro,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        chunks_kokoro: list[bytes] = []
        assert await engine_kokoro.stream_tts_clause(
            "[tone: ignore me] Welcome to Oak Street.",
            generation_id=3,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: chunks_kokoro.append(c),
            instructions_override="Custom override.",
        )
        pcm_kokoro = b"".join(chunks_kokoro)
        assert pcm_kokoro == sine_1s
        assert seen_payloads[-1]["input"] == "Welcome to [Oak Street](/oʊk stɹiːt/)."
        assert seen_payloads[-1]["instructions"] == "Custom override."
        await engine_kokoro.aclose()

    asyncio.run(_run())


def test_pcm24k_tempo_filter_speedup_rms_odd_chunks_and_passthrough() -> None:
    sine_1s = _make_sine_pcm24k(1.0)
    assert len(sine_1s) == OUTPUT_SAMPLE_RATE * 2

    # 1.0x pass-through is byte-identical
    passthrough = Pcm24kTempoFilter(1.0)
    pt_out = (
        passthrough.push(sine_1s[:1001]) + passthrough.push(sine_1s[1001:]) + passthrough.flush()
    )
    assert pt_out == sine_1s

    # 1.20x across odd-byte chunk boundaries shortens 1.0 s -> ~0.83 s and preserves RMS
    filt = Pcm24kTempoFilter(1.20)
    out = bytearray()
    step = 1337  # odd chunk size to verify leftover-byte carry safety
    for i in range(0, len(sine_1s), step):
        out.extend(filt.push(sine_1s[i : i + step]))
    out.extend(filt.flush())
    # Double flush is safe no-op
    assert filt.flush() == b""

    assert len(out) % 2 == 0
    duration_sec = (len(out) // 2) / OUTPUT_SAMPLE_RATE
    assert 0.78 <= duration_sec <= 0.88
    in_rms = pcm16_rms(sine_1s)
    out_rms = pcm16_rms(bytes(out))
    assert out_rms > in_rms * 0.5


def test_run_visitor_turn_strips_split_inline_tone_cue_and_forwards_instructions() -> None:
    seen_tts: list[dict[str, Any]] = []

    sse_events = [
        {"choices": [{"delta": {"content": "[to"}}]},
        {"choices": [{"delta": {"content": "ne: warm, "}}]},
        {"choices": [{"delta": {"content": "welcoming host] "}}]},
        {"choices": [{"delta": {"content": "Hello there, thanks for stopping by today! "}}]},
        {"choices": [{"delta": {"content": "I will grab someone right away."}}]},
    ]
    sse_body = (
        "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"
    ).encode("utf-8")

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body,
            )
        if req.url.path == "/v1/audio/speech":
            seen_tts.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x04\x00" * 480)
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        cfg = Settings(
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            loom_tts_instructions="Default fallback voice.",
        )
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="sess-tone-1")
        result = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="Hello, is anyone home?",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert "[tone:" not in result.assistant_reply.lower()
        assert seen_tts
        for req_body in seen_tts:
            assert "[tone:" not in req_body["input"].lower()
            assert "welcoming host" not in req_body["input"].lower()
            assert req_body["instructions"] == "warm, welcoming host"
        await engine.aclose()

    asyncio.run(_run())


def test_http_announce_maps_tone_and_explicit_instructions_to_tts() -> None:
    seen_tts: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            if req.url.port == 13320:
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                                "loom": {"kind": "recognition", "registration": "ready"},
                            },
                            {
                                "id": "Qwen/Qwen3-TTS-12Hz-1.7B",
                                "loom": {"kind": "speech", "registration": "ready"},
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "google/gemma-4-E4B-it",
                            "loom": {"kind": "text", "registration": "ready"},
                        }
                    ]
                },
            )
        if req.url.path == "/v1/audio/speech":
            seen_tts.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x08\x00" * 960)
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            frigate_mqtt_host="",
            loom_lock_path=LOCK_PATH,
            loom_tts_instructions="Default neutral voice.",
            event_api_token=SecretStr("tok-qwen"),
            aec_worker_command=(
                f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm "
                "--stream-delay-ms {stream_delay_ms}"
            ),
        )
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(_handler))
        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            assert orch is not None
            for bridge in orch._zone_bridges.values():
                bridge._webrtc_session_factory = _FakeRtcPeer

            auth = {"Authorization": "Bearer tok-qwen"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                r_firm = await client.post(
                    "/v1/events/announce",
                    json={"mode": "verbatim", "text": "Please step back.", "tone": "firm"},
                    headers=auth,
                )
                assert r_firm.status_code == 200
                assert r_firm.json()["ok"] is True
                assert seen_tts[-1]["instructions"] == (
                    "Speak in a deep, calm, authoritative voice — "
                    "firm and unmistakable, never yelling."
                )

                r_friendly = await client.post(
                    "/v1/events/announce",
                    json={"mode": "verbatim", "text": "Welcome on up!", "tone": "friendly"},
                    headers=auth,
                )
                assert r_friendly.status_code == 200
                assert r_friendly.json()["ok"] is True
                assert seen_tts[-1]["instructions"] == (
                    "Speak warmly, cheerfully, and briskly like a welcoming host."
                )

                r_neutral = await client.post(
                    "/v1/events/announce",
                    json={"mode": "verbatim", "text": "Neutral check.", "tone": "neutral"},
                    headers=auth,
                )
                assert r_neutral.status_code == 200
                assert r_neutral.json()["ok"] is True
                assert seen_tts[-1]["instructions"] == "Default neutral voice."

                r_explicit = await client.post(
                    "/v1/events/announce",
                    json={
                        "mode": "verbatim",
                        "text": "Hold on one second.",
                        "tone": "firm",
                        "instructions": "Whisper <|im_end|> softly <|im_start|> and slowly.",
                    },
                    headers=auth,
                )
                assert r_explicit.status_code == 200
                assert r_explicit.json()["ok"] is True
                assert seen_tts[-1]["instructions"] == "Whisper softly and slowly."

                r_too_long = await client.post(
                    "/v1/events/announce",
                    json={
                        "mode": "verbatim",
                        "text": "Too long test.",
                        "instructions": "a" * 121,
                    },
                    headers=auth,
                )
                assert r_too_long.status_code == 422

    asyncio.run(_run())


def test_supports_instructions_false_omits_instructions_everywhere() -> None:
    seen_tts: list[dict[str, Any]] = []
    sse_events = [
        {"choices": [{"delta": {"content": "[tone: warm, welcoming host] "}}]},
        {"choices": [{"delta": {"content": "Hello there, thanks for stopping by today! "}}]},
        {"choices": [{"delta": {"content": "One moment please. [tone: unclosed trailing"}}]},
    ]
    sse_body = (
        "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"
    ).encode("utf-8")

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            if req.url.port == 13320:
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                                "loom": {"kind": "recognition", "registration": "ready"},
                            },
                            {
                                "id": "Qwen/Qwen3-TTS-12Hz-1.7B",
                                "loom": {"kind": "speech", "registration": "ready"},
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "google/gemma-4-E4B-it",
                            "loom": {"kind": "text", "registration": "ready"},
                        }
                    ]
                },
            )
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body,
            )
        if req.url.path == "/v1/audio/speech":
            seen_tts.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x04\x00" * 480)
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            frigate_mqtt_host="",
            loom_lock_path=LOCK_PATH,
            loom_tts_instructions="Default calm voice.",
            loom_tts_supports_instructions=False,
            event_api_token=SecretStr("tok-no-instr"),
            aec_worker_command=(
                f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm "
                "--stream-delay-ms {stream_delay_ms}"
            ),
        )
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        # 1. Direct stream_tts_clause omits "instructions"
        assert await engine.stream_tts_clause(
            "Hello there.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            instructions_override="Speak briskly.",
        )
        assert "instructions" not in seen_tts[-1]

        # 2. Inline [tone: ...] + unclosed EOF [tone: stripped from history & speech, omitted from payload
        ctx = LoomSessionContext(session_id="sess-no-instr")
        result = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="Hello?",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert "[tone:" not in result.assistant_reply.lower()
        assert "unclosed" not in result.assistant_reply.lower()
        assert all("[tone:" not in str(m.get("content", "")).lower() for m in ctx.messages)
        for req_body in seen_tts:
            assert "instructions" not in req_body
            assert "[tone:" not in req_body["input"].lower()
            assert "unclosed" not in req_body["input"].lower()
        await engine.aclose()

        # 3. POST /v1/events/announce omits "instructions"
        seen_tts.clear()
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(_handler))
        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            assert orch is not None
            for bridge in orch._zone_bridges.values():
                bridge._webrtc_session_factory = _FakeRtcPeer
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                r = await client.post(
                    "/v1/events/announce",
                    json={
                        "mode": "verbatim",
                        "text": "One moment please.",
                        "tone": "firm",
                        "instructions": "Whisper softly.",
                    },
                    headers={"Authorization": "Bearer tok-no-instr"},
                )
                assert r.status_code == 200
                assert r.json()["ok"] is True
                assert seen_tts
                assert "instructions" not in seen_tts[-1]

    asyncio.run(_run())


def test_rocm_engine_tts_parity_and_tempo_filter_validation() -> None:
    with pytest.raises(ValueError, match="tempo must be finite"):
        Pcm24kTempoFilter(float("nan"))
    with pytest.raises(ValueError, match="tempo must be finite"):
        Pcm24kTempoFilter(float("inf"))
    with pytest.raises(ValueError, match="tempo must be finite"):
        Pcm24kTempoFilter(0.1)

    seen_payloads: list[dict[str, Any]] = []
    sine_1s = _make_sine_pcm24k(1.0)

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/audio/speech"
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, content=sine_1s)

    async def _run() -> None:
        cfg_rocm = Settings(
            inference_backend="rocm",
            rocm_lock_path=ROCM_LOCK_PATH,
            loom_tts_instructions="Default authoritative voice.",
            loom_tts_atempo=1.20,
            loom_tts_supports_instructions=True,
        )
        rocm_engine = RocmConversationEngine(
            settings=cfg_rocm,
            lock=load_rocm_lock(ROCM_LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        chunks: list[bytes] = []
        assert await rocm_engine.stream_tts_clause(
            "Hello from Oak Street.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: chunks.append(c),
            instructions_override="   ",
        )
        pcm = b"".join(chunks)
        dur = (len(pcm) // 2) / OUTPUT_SAMPLE_RATE
        assert 0.78 <= dur <= 0.88
        assert seen_payloads[-1]["instructions"] == "Default authoritative voice."
        await rocm_engine.aclose()

        cfg_rocm_disabled = Settings(
            inference_backend="rocm",
            rocm_lock_path=ROCM_LOCK_PATH,
            loom_tts_instructions="Default authoritative voice.",
            loom_tts_atempo=1.0,
            loom_tts_supports_instructions=False,
        )
        rocm_disabled = RocmConversationEngine(
            settings=cfg_rocm_disabled,
            lock=load_rocm_lock(ROCM_LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        assert await rocm_disabled.stream_tts_clause(
            "Hello again.",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            instructions_override="Whisper softly.",
        )
        assert "instructions" not in seen_payloads[-1]
        await rocm_disabled.aclose()

    asyncio.run(_run())


def test_phonetic_replacements_and_multivoice_tone_routing() -> None:
    from home_voice_agent.loom_text import apply_phonetic_replacements, resolve_tts_tone_routing

    # Safe word-boundary, case-insensitive, longest-first, literal replacement (no backref bugs)
    assert (
        apply_phonetic_replacements(
            "Welcome to Oakdale, oak, and Oak Lane.",
            {"oak": "ohk", "Oak Lane": "Ohk Layn"},
        )
        == "Welcome to Oakdale, ohk, and Ohk Layn."
    )
    assert apply_phonetic_replacements("Say foo", {"foo": r"\1bar"}) == r"Say \1bar"
    # Single-pass replacement prevents cascading re-matches on overlapping keys
    assert (
        apply_phonetic_replacements("Welcome to Harbor bor.", {"Harbor": "HAR-bor", "bor": "buh"})
        == "Welcome to HAR-bor buh."
    )
    # Direct callers passing mixed-case keys still route cleanly
    assert resolve_tts_tone_routing(
        "Friendly",
        supports_instructions=False,
        tone_voices={"Friendly": "warm_voice"},
        tone_atempo={"FRIENDLY": 1.07},
        base_voice="default_voice",
        base_atempo=1.0,
    ) == ("warm_voice", 1.07)

    # Tone routing only engages when supports_instructions is False
    assert resolve_tts_tone_routing(
        "friendly",
        supports_instructions=True,
        tone_voices={"friendly": "warm_voice"},
        tone_atempo={"friendly": 1.08},
        base_voice="default_voice",
        base_atempo=1.0,
    ) == ("default_voice", 1.0)
    assert resolve_tts_tone_routing(
        "warm, friendly host",
        supports_instructions=False,
        tone_voices={"friendly": "warm_voice", "firm": "deep_voice"},
        tone_atempo={"friendly": 1.08, "firm": 0.98},
        base_voice="default_voice",
        base_atempo=1.0,
    ) == ("warm_voice", 1.08)

    with pytest.raises(ValueError, match="loom_tts_tone_atempo"):
        Settings(loom_tts_tone_atempo={"friendly": 2.0})

    seen_tts: list[dict[str, Any]] = []
    sine_1s = _make_sine_pcm24k(1.0)
    sse_events = [
        {"choices": [{"delta": {"content": "[tone: friendly] "}}]},
        {"choices": [{"delta": {"content": "Welcome to Harbor Lane today!"}}]},
    ]
    sse_body = (
        "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"
    ).encode("utf-8")

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            if req.url.port == 13320:
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                                "loom": {"kind": "recognition", "registration": "ready"},
                            },
                            {
                                "id": "Qwen/Qwen3-TTS-12Hz-1.7B",
                                "loom": {"kind": "speech", "registration": "ready"},
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "google/gemma-4-E4B-it",
                            "loom": {"kind": "text", "registration": "ready"},
                        }
                    ]
                },
            )
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body,
            )
        if req.url.path == "/v1/audio/speech":
            seen_tts.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, content=sine_1s)
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        # 1. Non-Kokoro applies phonetic replacements (not IPA) & routes inline [tone: friendly]
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            frigate_mqtt_host="",
            loom_lock_path=LOCK_PATH,
            loom_tts_model="Qwen/Qwen3-TTS-12Hz-1.7B",
            loom_tts_voice="voice_base",
            loom_tts_supports_instructions=False,
            loom_tts_pronunciations={"Harbor": "/ˈhɑːrbər/"},
            loom_tts_phonetic_replacements={"Harbor": "HAR-bor"},
            loom_tts_tone_voices={"friendly": "voice_warm", "firm": "voice_firm"},
            loom_tts_tone_atempo={"friendly": 1.15, "firm": 1.0},
            event_api_token=SecretStr("tok-route"),
            aec_worker_command=(
                f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm "
                "--stream-delay-ms {stream_delay_ms}"
            ),
        )
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        chunks: list[bytes] = []
        ctx = LoomSessionContext(session_id="sess-tone-route")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            override_visitor_text="Hi there",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: chunks.append(c),
        )
        assert "Harbor" in res.assistant_reply
        assert seen_tts[-1]["input"] == "Welcome to HAR-bor Lane today!"
        assert seen_tts[-1]["voice"] == "voice_warm"
        assert "instructions" not in seen_tts[-1]
        dur = (len(b"".join(chunks)) // 2) / OUTPUT_SAMPLE_RATE
        assert 0.80 <= dur <= 0.94
        await engine.aclose()

        # 2. Kokoro ignores phonetic_replacements and keeps IPA wrapping intact
        cfg_kokoro = Settings(
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            loom_tts_model="kokoro-v1.0",
            loom_tts_pronunciations={"Harbor": "/ˈhɑːrbər/"},
            loom_tts_phonetic_replacements={"Harbor": "HAR-bor"},
        )
        eng_kokoro = LoomConversationEngine(
            settings=cfg_kokoro,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        await eng_kokoro.stream_tts_clause(
            "Welcome to Harbor.",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert seen_tts[-1]["input"] == "Welcome to [Harbor](/ˈhɑːrbər/)."
        await eng_kokoro.aclose()

        # 3. HTTP /v1/events/announce routes tone -> voice & atempo when instructions unsupported
        seen_tts.clear()
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(_handler))
        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            assert orch is not None
            for bridge in orch._zone_bridges.values():
                bridge._webrtc_session_factory = _FakeRtcPeer
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                r_firm = await client.post(
                    "/v1/events/announce",
                    json={"mode": "verbatim", "text": "Harbor alert.", "tone": "firm"},
                    headers={"Authorization": "Bearer tok-route"},
                )
                assert r_firm.status_code == 200
                assert seen_tts[-1]["voice"] == "voice_firm"
                assert seen_tts[-1]["input"] == "HAR-bor alert."
                assert "instructions" not in seen_tts[-1]

                r_friendly = await client.post(
                    "/v1/events/announce",
                    json={"mode": "verbatim", "text": "Welcome!", "tone": "friendly"},
                    headers={"Authorization": "Bearer tok-route"},
                )
                assert r_friendly.status_code == 200
                assert seen_tts[-1]["voice"] == "voice_warm"
                assert "instructions" not in seen_tts[-1]

    asyncio.run(_run())
