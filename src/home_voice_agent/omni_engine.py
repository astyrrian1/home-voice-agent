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
import re
from collections.abc import Callable
from typing import Any, Literal

import httpx

from .loom_engine import LoomConversationEngine, LoomSessionContext, LoomTurnResult
from .loom_lock import LoomLockfile
from .loom_text import OccupantNotification
from .metrics import AgentMetrics
from .prompts import PromptCatalog
from .settings import Settings

LOGGER = logging.getLogger(__name__)

_OMNI_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_OMNI_UNCLOSED_THINK_RE = re.compile(r"<think\b.*$", re.DOTALL | re.IGNORECASE)
_OMNI_ROLE_PREFIX_RE = re.compile(
    r"^(?:<\|im_start\|>\s*(?:assistant|user)\s*\n?|(?:assistant|user)\s*:\s*)+",
    re.IGNORECASE,
)
_SPANISH_HINT_RE = re.compile(
    r"[¿¡]|\b(?:hola|buenos?\s+(?:d[ií]as|tardes|noches)|traigo|tengo|paquete|entrega|firma|gracias|por\s+favor|disculp[ae]|emergencia|agua|tuber[ií]a|fuga|oferta|estimado|dejarlo|puerta)\b",
    re.IGNORECASE,
)
_URGENT_HINT_RE = re.compile(
    r"\b(?:emergency|emergencia|urgent|urgente|water|agua|pipe|tuber[ií]a|burst|leak|fuga|flood|fire|incendio|smoke|humo|gas|alarm|alarma|911|injured|bleeding|help|ayuda)\b",
    re.IGNORECASE,
)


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


def strip_omni_role_prefix(text: str) -> str:
    """Strip leaked Qwen3-Omni `<think>` tags or role prefixes (`Assistant:`, `User:`)."""
    if not text:
        return ""
    cleaned = _OMNI_THINK_BLOCK_RE.sub("", text)
    cleaned = _OMNI_UNCLOSED_THINK_RE.sub("", cleaned).lstrip()
    return _OMNI_ROLE_PREFIX_RE.sub("", cleaned).strip()


def build_omni_empty_reply_fallback(
    *,
    visitor_transcript: str,
    notification: OccupantNotification | None,
    end_requested: bool,
) -> str:
    """Return a concise EN/ES spoken fallback when Qwen3-Omni Turn-2 emits empty text."""
    is_spanish = bool(_SPANISH_HINT_RE.search(visitor_transcript))
    combined = f"{visitor_transcript} {notification.purpose if notification else ''}"
    is_urgent = bool(_URGENT_HINT_RE.search(combined))

    if notification is not None:
        if end_requested:
            if is_spanish:
                return "Muchas gracias. Puede dejarlo junto a la puerta. ¡Que tenga un buen día!"
            return "Thank you! Please feel free to leave it by the door, and have a great day."
        if is_urgent:
            if is_spanish:
                return "Gracias por avisar. Ya alerté a la casa de inmediato sobre esto."
            return "Thank you for letting us know—I've alerted the household right away."
        if is_spanish:
            return "Gracias, ya avisé a la casa. Un momento, por favor."
        return "Got it, thank you—I've let the household know you're here."
    if end_requested:
        if is_spanish:
            return "No gracias, no estamos interesados hoy. Que tenga un buen día."
        return "No thank you, we're not interested today. Have a great day."
    return ""


def adapt_omni_system_prompt(base_prompt: str) -> str:
    """Adapt the shared concierge prompt for Qwen3-Omni's tool-call-first behavior.

    Live Suite-4 A/B on `Qwen3-Omni-30B-A3B-Instruct` showed Gemma-4's
    spoken-first ordering caused `4/10` Notify recall (`finish: stop` with text
    only). Switching to tool-call-first ordering raised Notify recall to `10/10`.
    Explicit guardrails below curb false notifies on greeting/name-only/ambient
    audio, premature `end_session` on signature deliveries, empty replies on
    time/weather questions, and leaked `"Assistant:"` role prefixes.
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
    adapted = adapted.replace(
        "For unsolicited solicitors, canvassers, petitions, or fundraisers, decline politely in one sentence first without `notify_occupants`, then call `end_session`.",
        "For unsolicited solicitors, canvassers, petitions, or fundraisers, call `end_session` (without `notify_occupants`) and decline politely in one sentence.",
    )
    omni_guardrails = (
        "\n\nQWEN3-OMNI GUARDRAILS:\n"
        '- NEVER call `notify_occupants` or `end_session` on a greeting-only turn, a name-only turn (e.g., "My name is Alex"), unclear fragments, or ambient non-speech (dog bark, traffic, wind, background noise). Ask warmly how you can help instead.\n'
        "- NEVER call `end_session` when a delivery requires a signature, hand-off, or waiting (call ONLY `notify_occupants` and keep the conversation open).\n"
        "- If the visitor asks the time or weather, answer concisely using `<trusted_environment_context>` in plain spoken words and steer back to asking their name and how you can help—do NOT call any tools and never return an empty reply.\n"
        '- Speak directly to the visitor with NO role prefixes (never start with "Assistant:" or "user").'
    )
    return f"{adapted.rstrip()}{omni_guardrails}"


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

    def _extra_llm_body(self) -> dict[str, Any]:
        # Preserve chat_template_kwargs.enable_thinking=False because Qwen3-Omni's
        # llm_config.json defaults thinking_default=true.
        return {
            **super()._extra_llm_body(),
            **self.build_omni_chat_extras(),
        }

    def build_omni_system_prompt(self, base_prompt: str) -> str:
        """Return the Qwen3-Omni tool-call-first system prompt."""
        return adapt_omni_system_prompt(base_prompt)

    def _build_system_prompt(self, ctx: LoomSessionContext) -> str:
        return self.build_omni_system_prompt(super()._build_system_prompt(ctx))

    def _build_step2_assistant_message(
        self,
        *,
        step1_preamble: str,
        tool_calls: list[dict[str, Any]],
    ) -> dict[str, Any]:
        # Qwen3-Omni's Hermes template sets trim_content=false and
        # content_call_separator="\n"; pass "" rather than None on Step 2.
        return {
            "role": "assistant",
            "content": step1_preamble or "",
            "tool_calls": tool_calls,
        }

    def build_omni_followup_extras(
        self,
        *,
        already_notified: bool,
        fn_name: str = "notify_occupants",
        end_requested: bool = False,
    ) -> dict[str, Any]:
        """Return Strategy B tool-result guidance for Turn-2 spoken replies.

        Empirical Path 2C finding: `tools=None` broke Qwen3-Omni's chat template
        and Loom ignored `tool_choice="none"`. Keeping `tools` present with an
        explicit spoken-reply `next_action` instruction steers Qwen3-Omni to
        speak directly without emitting extra tool calls.
        """
        if fn_name == "end_session":
            return {
                "next_action": (
                    "Speak one short, polite closing sentence to the visitor now "
                    "(if they are an unsolicited solicitor, decline politely). "
                    "Do NOT call any further tools."
                )
            }
        if end_requested:
            return {
                "next_action": (
                    "Thank the visitor warmly in their language, invite them to leave "
                    "the item by the door, and wish them a good day in one short sentence. "
                    "Do NOT tell them to wait. Do NOT call any further tools."
                )
            }
        if already_notified:
            return {
                "next_action": (
                    "Speak one short natural sentence to the visitor now. "
                    "Do NOT call any further tools."
                )
            }
        return {}

    def _build_tool_result_payload(
        self,
        fn_name: str,
        *,
        end_requested: bool,
        was_already_notified: bool,
        catalog: PromptCatalog,
    ) -> dict[str, Any]:
        payload = super()._build_tool_result_payload(
            fn_name,
            end_requested=end_requested,
            was_already_notified=was_already_notified,
            catalog=catalog,
        )
        extras = self.build_omni_followup_extras(
            already_notified=(fn_name == "notify_occupants") or was_already_notified,
            fn_name=fn_name,
            end_requested=end_requested,
        )
        if extras:
            payload.update(extras)
        return payload

    def _sanitize_model_reply(self, reply_text: str) -> str:
        return strip_omni_role_prefix(reply_text)

    def _fallback_post_tool_reply(
        self,
        *,
        ctx: LoomSessionContext,
        visitor_transcript: str,
        notification: OccupantNotification | None,
        end_requested: bool,
    ) -> str:
        fallback = build_omni_empty_reply_fallback(
            visitor_transcript=visitor_transcript,
            notification=notification,
            end_requested=end_requested,
        )
        if fallback:
            LOGGER.warning(
                "Qwen3-Omni returned empty post-tool reply on %s (notified=%s, end=%s); "
                "emitting contextual fallback reply",
                ctx.session_id,
                notification is not None,
                end_requested,
            )
        return fallback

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
