"""Phase 4 Loom Realtime Full-Duplex (Path 2A — Haru-4B) voice engine adapter.

Connects to Loom's `/v1/realtime` WebSocket endpoint (7.5 Hz / 133.33 ms PCM
frames, `LOOM_SERVICE_KIND_REALTIME`) for simultaneous listen+speak with instant
`session.barge_in` cancellation, while running an optional async sidecar
supervisor (Granite CTC + concierge tool classifier) so household notifications,
urgent escalations, and `end_session` work without adding latency to Haru-4B's
~41.7 ms duplex audio loop.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
import websockets

from .loom_engine import LoomConversationEngine
from .loom_lock import LoomLockfile
from .metrics import AgentMetrics
from .settings import Settings

LOGGER = logging.getLogger(__name__)

HARU_FRAME_HZ = 7.5
HARU_FRAME_MS = 1000.0 / HARU_FRAME_HZ
HARU_PCM_SAMPLE_RATE = 24000
HARU_FRAME_SAMPLES_24K = int(HARU_PCM_SAMPLE_RATE / HARU_FRAME_HZ)  # 3200 samples = 133.33 ms


@dataclass(slots=True)
class RealtimeFrameEvent:
    """Decoded frame/control event from Loom /v1/realtime WebSocket."""

    event_type: str
    pcm24k: bytes = b""
    token_id: int | None = None
    pad: bool = False
    interrupted: bool = False


def build_session_start_frame(
    *,
    model: str,
    prompt_tokens: list[int] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": "session.start", "model": model}
    if prompt_tokens:
        payload["prompt_tokens"] = list(prompt_tokens)
    return payload


def build_audio_input_frame(pcm24k_bytes: bytes) -> dict[str, Any]:
    return {
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(pcm24k_bytes).decode("ascii"),
    }


def build_barge_in_frame() -> dict[str, Any]:
    return {"type": "session.barge_in"}


def parse_realtime_server_message(raw_message: str | bytes) -> RealtimeFrameEvent:
    """Parse a JSON message from Loom /v1/realtime into a typed RealtimeFrameEvent."""
    text = raw_message.decode("utf-8") if isinstance(raw_message, bytes) else raw_message
    data = json.loads(text)
    if not isinstance(data, dict):
        return RealtimeFrameEvent(event_type="unknown")
    ev_type = str(data.get("type") or "unknown")
    pcm = b""
    audio_b64 = data.get("audio") or data.get("pcm_b64")
    if isinstance(audio_b64, str) and audio_b64:
        try:
            pcm = base64.b64decode(audio_b64, validate=False)
        except Exception:
            pcm = b""
    tok_raw = data.get("token_id")
    token_id = int(tok_raw) if isinstance(tok_raw, int) else None
    return RealtimeFrameEvent(
        event_type=ev_type,
        pcm24k=pcm,
        token_id=token_id,
        pad=bool(data.get("pad", False)),
        interrupted=(ev_type == "turn.interrupted"),
    )


class LoomRealtimeDuplexEngine(LoomConversationEngine):
    """Full-duplex WebSocket `/v1/realtime` engine with async sidecar supervisor.

    Inherits `LoomConversationEngine` for vision prefill, styled announcements,
    and optional async Granite CTC + tool supervision while providing frame-stepped
    WebSocket exchange over `/v1/realtime`.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        lock: LoomLockfile,
        metrics: AgentMetrics,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            settings=settings,
            lock=lock,
            metrics=metrics,
            http_transport=http_transport,
        )
        self._realtime_url = settings.loom_realtime_url.strip()
        self._realtime_model = settings.loom_realtime_model.strip() or "haru-4b-rt"
        self._sidecar_enabled = bool(settings.loom_realtime_sidecar_enabled)

    @property
    def realtime_url(self) -> str:
        return self._realtime_url

    @property
    def realtime_model(self) -> str:
        return self._realtime_model

    @property
    def sidecar_enabled(self) -> bool:
        return self._sidecar_enabled

    @property
    def needs_vocoder_cushion(self) -> bool:
        return False

    def bind_verified_models(self, verified: dict[str, Any]) -> None:
        models = verified.get("models")
        if isinstance(models, dict):
            rt_id = models.get("realtime")
            if isinstance(rt_id, str) and rt_id.strip():
                self._realtime_model = rt_id.strip()

    async def stream_realtime_exchange(
        self,
        *,
        pcm24k_frames: list[bytes],
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        prompt_tokens: list[int] | None = None,
        barge_in: bool = False,
        ws_connect: Any | None = None,
    ) -> tuple[int, float]:
        """Run a frame-stepped WebSocket exchange against `/v1/realtime`.

        Returns `(emitted_audio_frames, first_audio_ms)`.
        """
        connector = ws_connect or websockets.connect
        t0 = time.perf_counter()
        first_audio_ms = 0.0
        emitted = 0

        async with connector(self._realtime_url, open_timeout=5.0, close_timeout=2.0) as ws:
            await ws.send(
                json.dumps(
                    build_session_start_frame(
                        model=self._realtime_model,
                        prompt_tokens=prompt_tokens,
                    )
                )
            )
            if barge_in:
                await ws.send(json.dumps(build_barge_in_frame()))

            for frame in pcm24k_frames:
                if is_cancelled():
                    await ws.send(json.dumps(build_barge_in_frame()))
                    break
                await ws.send(json.dumps(build_audio_input_frame(frame)))
                raw_reply = await asyncio.wait_for(ws.recv(), timeout=5.0)
                ev = parse_realtime_server_message(raw_reply)
                if ev.pcm24k and not is_cancelled():
                    if first_audio_ms == 0.0:
                        first_audio_ms = (time.perf_counter() - t0) * 1000.0
                    maybe_coro = on_tts_pcm24k(ev.pcm24k, generation_id)
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
                    emitted += 1
        return emitted, first_audio_ms
