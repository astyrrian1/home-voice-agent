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
import binascii
import logging
from collections.abc import Callable
from typing import Any, Literal

import httpx

from .loom_engine import LoomConversationEngine, LoomSessionContext, LoomTurnResult
from .loom_lock import LoomLockfile
from .loom_text import (
    OccupantNotification,
    adapt_omni_system_prompt,
    build_omni_empty_reply_fallback,
    build_omni_followup_extras,
    is_qwen3_omni_model,
    strip_omni_role_prefix,
)
from .metrics import AgentMetrics
from .prompts import PromptCatalog
from .settings import Settings

LOGGER = logging.getLogger(__name__)

__all__ = [
    "LoomOmniEngine",
    "adapt_omni_system_prompt",
    "build_omni_empty_reply_fallback",
    "build_omni_followup_extras",
    "decode_audio_delta_pcm24k",
    "is_qwen3_omni_model",
    "strip_omni_role_prefix",
]


def _decode_b64_strict(b64: str) -> bytes:
    """Strictly decode a base64 string with validate=True, returning b'' on invalid input."""
    if not isinstance(b64, str) or not b64.strip():
        return b""
    try:
        return base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        LOGGER.warning("Ignoring malformed base64 audio delta from loom_omni")
        return b""


def decode_audio_delta_pcm24k(delta: dict[str, Any]) -> bytes:
    """Extract raw 24 kHz PCM16 bytes from an OpenAI-style streaming audio delta."""
    audio_obj = delta.get("audio")
    if not isinstance(audio_obj, dict):
        return b""
    b64 = audio_obj.get("data")
    if not isinstance(b64, str) or not b64.strip():
        return b""
    return _decode_b64_strict(b64)


class OmniAudioStreamDecoder:
    """Response-scoped strict base64 PCM16 decoder with odd-byte carry handling."""

    def __init__(self) -> None:
        self._carry = b""

    def feed_delta(self, delta: dict[str, Any]) -> bytes:
        """Decode one SSE delta, carrying any trailing odd byte to the next chunk."""
        raw = decode_audio_delta_pcm24k(delta)
        if not raw:
            return b""
        combined = self._carry + raw
        even_len = len(combined) & ~1
        self._carry = combined[even_len:]
        return combined[:even_len]

    def finish(self) -> None:
        """Verify no dangling odd PCM16 byte remains at stream EOF."""
        if self._carry:
            raise ValueError("truncated odd-byte PCM16 stream")


class OmniTranscriptDeduplicator:
    """Response-scoped deduplicator across content and audio.transcript channels.

    Handles all four orderings (`content`-then-`transcript`,
    `transcript`-then-`content`, `content`-only, `transcript`-only) by locking
    to the first non-whitespace text channel observed for the response.
    """

    def __init__(self) -> None:
        self._channel: Literal["content", "transcript"] | None = None
        self._parts: list[str] = []

    def _feed_channel(self, channel: Literal["content", "transcript"], text: str) -> str:
        if not isinstance(text, str) or not text:
            return ""
        if self._channel is None:
            if not text.strip():
                return ""
            self._channel = channel
        elif self._channel != channel:
            return ""
        self._parts.append(text)
        return text

    def feed_content(self, text: str) -> str:
        """Feed a `delta.content` text piece and return it if not deduplicated."""
        return self._feed_channel("content", text)

    def feed_transcript(self, text: str) -> str:
        """Feed a `delta.audio.transcript` text piece and return it if not deduplicated."""
        return self._feed_channel("transcript", text)

    def feed_delta(self, delta: dict[str, Any]) -> str:
        """Feed an SSE delta object and return the deduplicated text contribution."""
        pieces: list[str] = []
        content = delta.get("content")
        if isinstance(content, str) and content:
            piece = self.feed_content(content)
            if piece:
                pieces.append(piece)
        audio_obj = delta.get("audio")
        if isinstance(audio_obj, dict):
            transcript = audio_obj.get("transcript")
            if isinstance(transcript, str) and transcript:
                piece = self.feed_transcript(transcript)
                if piece:
                    pieces.append(piece)
        return "".join(pieces)

    def text(self) -> str:
        """Return the complete deduplicated text accumulated for this response."""
        return "".join(self._parts)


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
        self.llm_model_id = self._omni_model_id
        self._native_audio_output = bool(settings.loom_omni_audio_output_enabled)
        self._omni_voice = settings.loom_omni_voice.strip() or "chelsie"
        self._tap_mode: Literal["off", "optional", "required"] = settings.loom_omni_tap_mode
        self._suppress_on_tool_call = bool(settings.loom_omni_suppress_on_tool_call)

    @property
    def native_audio_output_enabled(self) -> bool:
        return self._native_audio_output

    @property
    def omni_voice(self) -> str:
        return self._omni_voice

    @property
    def tap_mode(self) -> Literal["off", "optional", "required"]:
        return self._tap_mode

    @property
    def suppress_on_tool_call(self) -> bool:
        return self._suppress_on_tool_call

    @property
    def needs_vocoder_cushion(self) -> bool:
        return not self._native_audio_output

    def _create_native_audio_decoder(self) -> OmniAudioStreamDecoder:
        return OmniAudioStreamDecoder()

    def _create_transcript_deduplicator(self) -> OmniTranscriptDeduplicator:
        return OmniTranscriptDeduplicator()

    def _loom_session_headers(self, ctx: LoomSessionContext) -> dict[str, str]:
        if self._native_audio_output and self._tap_mode != "off":
            return {}
        return super()._loom_session_headers(ctx)

    def bind_verified_models(self, verified: dict[str, Any]) -> None:
        """Bind Qwen3-Omni model ID from /readyz verification payload."""
        models = verified.get("models")
        if isinstance(models, dict):
            omni_id = models.get("omni")
            if isinstance(omni_id, str) and omni_id.strip():
                self._omni_model_id = omni_id.strip()
        self.llm_model_id = self._omni_model_id

    def build_omni_chat_extras(self) -> dict[str, Any]:
        """Return extra OpenAI chat payload fields for native Talker audio streaming."""
        if not self._native_audio_output:
            return {}
        return {
            "modalities": ["text", "audio"],
            "audio": {
                "format": "pcm16",
                "sample_rate": 24000,
                "voice": self._omni_voice,
                "suppress_on_tool_call": self._suppress_on_tool_call,
                "tap_mode": self._tap_mode,
            },
        }

    def _extra_llm_body(
        self,
        ctx: LoomSessionContext | None = None,
        *,
        llm_model_override: str | None = None,
    ) -> dict[str, Any]:
        # Omit chat_template_kwargs.enable_thinking=False for Qwen3-Omni-30B-A3B-Instruct:
        # its llm_config.json routes enable_thinking=False to generation_prompt_plain
        # (<think>\n\n</think>\n\n), poisoning logits into empty tool calls.
        return {
            **super()._extra_llm_body(ctx=ctx, llm_model_override=llm_model_override),
            **self.build_omni_chat_extras(),
        }

    def build_omni_system_prompt(self, base_prompt: str) -> str:
        """Return the Qwen3-Omni tool-call-first system prompt."""
        return adapt_omni_system_prompt(base_prompt)

    def _build_system_prompt(self, ctx: LoomSessionContext) -> str:
        return super()._build_system_prompt(ctx)

    def _build_step2_assistant_message(
        self,
        *,
        step1_preamble: str,
        tool_calls: list[dict[str, Any]],
        ctx: LoomSessionContext | None = None,
    ) -> dict[str, Any]:
        return super()._build_step2_assistant_message(
            step1_preamble=step1_preamble,
            tool_calls=tool_calls,
            ctx=ctx,
        )

    def build_omni_followup_extras(
        self,
        *,
        already_notified: bool,
        fn_name: str = "notify_occupants",
        end_requested: bool = False,
    ) -> dict[str, Any]:
        """Return Strategy B tool-result guidance for Turn-2 spoken replies."""
        return build_omni_followup_extras(
            already_notified=already_notified,
            fn_name=fn_name,
            end_requested=end_requested,
        )

    def _build_tool_result_payload(
        self,
        fn_name: str,
        *,
        end_requested: bool,
        was_already_notified: bool,
        catalog: PromptCatalog,
        ctx: LoomSessionContext | None = None,
    ) -> dict[str, Any]:
        return super()._build_tool_result_payload(
            fn_name,
            end_requested=end_requested,
            was_already_notified=was_already_notified,
            catalog=catalog,
            ctx=ctx,
        )

    def _sanitize_model_reply(
        self,
        reply_text: str,
        *,
        ctx: LoomSessionContext | None = None,
    ) -> str:
        return super()._sanitize_model_reply(reply_text, ctx=ctx)

    def _fallback_post_tool_reply(
        self,
        *,
        ctx: LoomSessionContext,
        visitor_transcript: str,
        notification: OccupantNotification | None,
        end_requested: bool,
    ) -> str:
        return super()._fallback_post_tool_reply(
            ctx=ctx,
            visitor_transcript=visitor_transcript,
            notification=notification,
            end_requested=end_requested,
        )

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
        self.llm_model_id = self._omni_model_id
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
