"""Phase 4 Loom Omni (Path 2C — Qwen3-Omni-30B-A3B) voice engine adapter.

Supports both:
- Hybrid mode (`loom_omni_audio_output_enabled=False`): Qwen3-Omni Thinker handles
  audio (`input_audio`) + vision (`image_url`) + tool calling on `:13327`, while
  external `Qwen3-TTS-1.7B` renders custom household voices on `:13320`.
- Native speech-to-speech mode (`loom_omni_audio_output_enabled=True`): requests
  streaming audio chunks (`modalities: ["text", "audio"]`, 24 kHz PCM16 base64
  deltas in OpenAI-compatible `delta.audio.data`) directly from Qwen3-Omni's
  Talker/Code2Wav while still extracting tool calls from the Thinker text stream
  and falling back cleanly to external TTS if a chunk carries text-only deltas.
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Callable
from typing import Any

import httpx

from .loom_engine import LoomConversationEngine, LoomSessionContext, LoomTurnResult
from .loom_lock import LoomLockfile
from .loom_text import OccupantNotification
from .metrics import AgentMetrics
from .settings import Settings

LOGGER = logging.getLogger(__name__)


def decode_audio_delta_pcm24k(delta: dict[str, Any]) -> bytes:
    """Extract raw 24 kHz PCM16 bytes from an OpenAI-style streaming audio delta."""
    audio_obj = delta.get("audio")
    if not isinstance(audio_obj, dict):
        return b""
    b64 = audio_obj.get("data")
    if not isinstance(b64, str) or not b64.strip():
        return b""
    try:
        return base64.b64decode(b64, validate=False)
    except Exception:
        LOGGER.warning("Ignoring malformed base64 audio delta from loom_omni")
        return b""


def adapt_omni_system_prompt(base_prompt: str) -> str:
    """Adapt the shared concierge prompt for Qwen3-Omni's tool-call-first behavior.

    Live Suite-4 A/B on `Qwen3-Omni-30B-A3B-Instruct` showed Gemma-4's
    spoken-first ordering caused `4/10` Notify recall (`finish: stop` with text
    only). Switching to tool-call-first ordering raised Notify recall to `10/10`
    (`End 6/10`, `0` leaks, `NAME_ONLY PASS`).
    """
    adapted = base_prompt.replace(
        "- **Spoken-first ordering:** Output your brief spoken acknowledgment as the **very first tokens** before invoking `notify_occupants` or `end_session` (never emit a tool call first).",
        "- **Tool-call ordering:** Whenever a visitor states why they are here (delivery, visit, service, or solicitation), **invoke the required tool(s) (`notify_occupants` and/or `end_session`) in the same turn**. Never only promise in text to notify the household without actually calling `notify_occupants`, and never say goodbye without actually calling `end_session`.",
    )
    adapted = adapted.replace(
        "Thank them warmly **in their language**, invite them to leave it by the door, wish them a good day (don't tell them to wait), and call **both** `notify_occupants` and `end_session` in that same turn.",
        "Call **both** `notify_occupants` and `end_session` **and** thank them warmly **in their language**, invite them to leave it by the door, and wish them a good day (don't tell them to wait).",
    )
    adapted = adapted.replace(
        'speak a brief phrase first (3\u20136 words, e.g. "Got it, thank you."), call `notify_occupants` in the same turn, then add at most one short friendly sentence.',
        "call `notify_occupants` in this turn and reply with a brief warm acknowledgment (one short sentence).",
    )
    return adapted.replace(
        "For unsolicited solicitors, canvassers, petitions, or fundraisers, decline politely in one sentence first without `notify_occupants`, then call `end_session`.",
        "For unsolicited solicitors, canvassers, petitions, or fundraisers, call `end_session` (without `notify_occupants`) and decline politely in one sentence.",
    )


class LoomOmniEngine(LoomConversationEngine):
    """VoiceEngine adapter for Qwen3-Omni-30B-A3B (hybrid and native S2S modes)."""

    def __init__(
        self,
        *,
        settings: Settings,
        lock: LoomLockfile,
        metrics: AgentMetrics,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        omni_settings = settings.model_copy(
            update={
                "loom_llm_url": settings.loom_omni_url,
                "loom_audio_input_enabled": True,
            }
        )
        super().__init__(
            settings=omni_settings,
            lock=lock,
            metrics=metrics,
            http_transport=http_transport,
        )
        self._omni_model_id = settings.loom_omni_model.strip() or "Qwen/Qwen3-Omni-30B-A3B-Instruct"
        self._native_audio_output = bool(settings.loom_omni_audio_output_enabled)

    @property
    def native_audio_output_enabled(self) -> bool:
        return self._native_audio_output

    @property
    def needs_vocoder_cushion(self) -> bool:
        return not self._native_audio_output

    def bind_verified_models(self, verified: dict[str, Any]) -> None:
        """Bind Qwen3-Omni model ID from /readyz verification payload."""
        models = verified.get("models")
        if isinstance(models, dict):
            omni_id = models.get("omni")
            if isinstance(omni_id, str) and omni_id.strip():
                self._omni_model_id = omni_id.strip()
        self._llm_model_id = self._omni_model_id

    def build_omni_chat_extras(self) -> dict[str, Any]:
        """Return extra OpenAI chat payload fields for native Talker audio streaming."""
        if not self._native_audio_output:
            return {}
        return {
            "modalities": ["text", "audio"],
            "audio": {"format": "pcm16", "sample_rate": 24000},
        }

    def build_omni_system_prompt(self, base_prompt: str) -> str:
        """Return the Qwen3-Omni tool-call-first system prompt."""
        return adapt_omni_system_prompt(base_prompt)

    def build_omni_followup_extras(self, *, already_notified: bool) -> dict[str, Any]:
        """Return Strategy B tool-result guidance after `notify_occupants` on Turn 2.

        Empirical Path 2C finding: `tools=None` broke Qwen3-Omni's chat template
        and Loom ignored `tool_choice="none"`. Keeping `tools` present with an
        explicit spoken-reply `next_action` instruction produced clean natural
        replies with zero raw JSON or role-turn leaks.
        """
        if already_notified:
            return {
                "next_action": (
                    "Speak one short natural sentence to the visitor now. "
                    "Do NOT call any further tools."
                )
            }
        return {}

    async def run_visitor_turn(
        self,
        *,
        ctx: LoomSessionContext,
        pcm16_16k: bytes,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        on_tts_clause_start: Callable[[str, int], None] | None = None,
        on_visitor_transcript: Callable[[str], None] | None = None,
        on_notification: Callable[[OccupantNotification], None] | None = None,
        override_visitor_text: str | None = None,
        override_stt_latency_seconds: float = 0.0,
        precomputed_transcript: tuple[str, float] | None = None,
        barge_in: bool = False,
    ) -> LoomTurnResult:
        self._llm_model_id = self._omni_model_id
        return await super().run_visitor_turn(
            ctx=ctx,
            pcm16_16k=pcm16_16k,
            generation_id=generation_id,
            is_cancelled=is_cancelled,
            on_tts_pcm24k=on_tts_pcm24k,
            on_tts_clause_start=on_tts_clause_start,
            on_visitor_transcript=on_visitor_transcript,
            on_notification=on_notification,
            override_visitor_text=override_visitor_text,
            override_stt_latency_seconds=override_stt_latency_seconds,
            precomputed_transcript=precomputed_transcript,
            barge_in=barge_in,
        )
