from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.metrics import AgentMetrics
from home_voice_agent.omni_engine import (
    LoomOmniEngine,
    adapt_omni_system_prompt,
    decode_audio_delta_pcm24k,
)
from home_voice_agent.prompts import load_prompt_catalog
from home_voice_agent.realtime_engine import (
    HARU_FRAME_HZ,
    HARU_FRAME_SAMPLES_24K,
    HARU_PCM_SAMPLE_RATE,
    LoomRealtimeDuplexEngine,
    build_audio_input_frame,
    build_barge_in_frame,
    build_session_start_frame,
    parse_realtime_server_message,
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
    assert hybrid.build_omni_chat_extras() == {}
    hybrid.bind_verified_models({"models": {"omni": "Qwen/Qwen3-Omni-30B-A3B-Instruct-Q4"}})
    assert hybrid._llm_model_id == "Qwen/Qwen3-Omni-30B-A3B-Instruct-Q4"

    native_cfg = Settings(
        passive_mode=True,
        stack_profile="loom-qwen3-omni-native",
    )
    native = LoomOmniEngine(settings=native_cfg, lock=lock, metrics=metrics)
    assert native.native_audio_output_enabled is True
    assert native.needs_vocoder_cushion is False
    assert native.build_omni_chat_extras() == {
        "modalities": ["text", "audio"],
        "audio": {"format": "pcm16", "sample_rate": 24000},
    }
    followup = native.build_omni_followup_extras(already_notified=True)
    assert "next_action" in followup
    assert "Do NOT call any further tools." in followup["next_action"]
    assert native.build_omni_followup_extras(already_notified=False) == {}

    base_prompt = load_prompt_catalog(settings=native_cfg).system_prompt_template
    adapted = native.build_omni_system_prompt(base_prompt)
    assert adapted == adapt_omni_system_prompt(base_prompt)
    assert "Spoken-first ordering:" not in adapted
    assert "Tool-call ordering:" in adapted
    assert "Never only promise in text to notify the household" in adapted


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
