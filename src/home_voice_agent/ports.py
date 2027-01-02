"""Thin structural typing seams for decoupled home control, media transport, and voice inference.

Zero inheritance or plugin registry required: any object providing these methods satisfies the
corresponding Protocol statically (mypy) and at runtime.
"""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .loom_engine import LoomSessionContext, LoomTurnResult
    from .loom_text import OccupantNotification
    from .speaker_queue import DoorbellSpeakerQueue

CONTEXT_KEY_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
_CONTEXT_KEY_RE = re.compile(CONTEXT_KEY_PATTERN)
MAX_RUNTIME_CONTEXT_KEYS = 32
MAX_RUNTIME_CONTEXT_CHARS = 300


class RuntimeContextStore:
    """Tiny keyed, TTL-aware in-memory context store shared by HomePlatform implementations."""

    def __init__(self, *, max_keys: int = MAX_RUNTIME_CONTEXT_KEYS) -> None:
        self._max_keys = max(1, int(max_keys))
        self._entries: dict[str, tuple[str, float | None]] = {}

    def _prune(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._entries.items() if exp is not None and exp <= now]
        for k in expired:
            del self._entries[k]

    def set(
        self,
        key: str,
        note: str,
        *,
        ttl_seconds: float | None = None,
        now: float | None = None,
    ) -> None:
        clean_key = (key or "").strip()
        if not _CONTEXT_KEY_RE.fullmatch(clean_key):
            raise ValueError(f"Invalid context key {key!r}")
        ts = time.monotonic() if now is None else float(now)
        self._prune(ts)
        clean_note = " ".join((note or "").split()).strip()[:MAX_RUNTIME_CONTEXT_CHARS]
        if not clean_note:
            self._entries.pop(clean_key, None)
            return
        if clean_key not in self._entries and len(self._entries) >= self._max_keys:
            raise ValueError(f"Maximum runtime context keys ({self._max_keys}) reached")
        expires_at: float | None = None
        if ttl_seconds is not None:
            ttl_f = float(ttl_seconds)
            if ttl_f <= 0.0:
                self._entries.pop(clean_key, None)
                return
            expires_at = ts + ttl_f
        self._entries[clean_key] = (clean_note, expires_at)

    def delete(self, key: str, *, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        self._prune(ts)
        return self._entries.pop((key or "").strip(), None) is not None

    def active_notes(self, *, now: float | None = None) -> list[str]:
        ts = time.monotonic() if now is None else float(now)
        self._prune(ts)
        return [note for _, (note, _) in sorted(self._entries.items())]

    def snapshot(self, *, now: float | None = None) -> dict[str, dict[str, Any]]:
        ts = time.monotonic() if now is None else float(now)
        self._prune(ts)
        return {
            key: {
                "note": note,
                "ttl_remaining_seconds": round(max(0.0, exp - ts), 1) if exp is not None else None,
            }
            for key, (note, exp) in sorted(self._entries.items())
        }


class HomePlatform(Protocol):
    """Home state, physical-door interlocks, and outbound household notifications."""

    ai_enabled: bool
    door_open: bool
    occupants_home_count: int
    on_door_opened: Callable[[], Awaitable[None]] | None
    on_ai_disabled: Callable[[], Awaitable[None]] | None
    on_button_pressed: Callable[[str], Awaitable[Any]] | None
    on_owner_action: Callable[[str, str, str], Awaitable[Any]] | None

    def is_door_cooldown_active(self) -> bool: ...

    def is_door_blocking_triggers(self) -> bool: ...

    def door_cooldown_remaining_seconds(self) -> float: ...

    async def set_door_open(self, is_open: bool) -> None: ...

    def set_runtime_context(
        self, key: str, note: str, *, ttl_seconds: float | None = None
    ) -> None: ...

    def delete_runtime_context(self, key: str) -> bool: ...

    def list_runtime_context(self) -> dict[str, dict[str, Any]]: ...

    def build_environment_context_note(self) -> str: ...

    async def fetch_camera_snapshot(self) -> bytes | None: ...

    async def dispatch_session_started(
        self,
        *,
        session_id: str,
        trigger_reason: str,
    ) -> None: ...

    async def dispatch_live_transcript_update(
        self,
        *,
        session_id: str,
        transcript_lines: list[str],
        session_ended: bool = False,
        ended_summary: str = "",
    ) -> None: ...

    async def dispatch_visitor_summary(
        self,
        *,
        session_id: str,
        notification: OccupantNotification,
        transcript_lines: list[str] | None = None,
    ) -> None: ...

    async def dispatch_clear_session_notification(self, *, session_id: str) -> None: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


class MediaTransport(Protocol):
    """Two-way camera/intercom audio transport and JPEG snapshot provider."""

    @property
    def talk_drain_connecting(self) -> bool: ...

    @property
    def talk_drain_failed(self) -> bool: ...

    def describe_streams(self) -> dict[str, str]: ...

    def iter_mic_pcm16_16k(self) -> AsyncIterator[bytes]: ...

    async def ensure_talk_drain(
        self,
        session_id: str,
        *,
        epoch: int,
        on_talk_ready: Callable[[], None],
        speaker_queue: DoorbellSpeakerQueue,
        request_inbound_audio: bool = True,
    ) -> bool: ...

    async def stop_talk_drain(self) -> None: ...

    async def fetch_snapshot_jpeg(self) -> bytes | None: ...

    async def aclose(self) -> None: ...


class VoiceEngine(Protocol):
    """Speech recognition, streaming multimodal LLM + tools, and 24 kHz PCM TTS."""

    tts_model_id: str

    @property
    def needs_vocoder_cushion(self) -> bool: ...

    def bind_verified_models(self, verified: dict[str, Any]) -> None: ...

    async def generate_greeting_text(
        self,
        *,
        environment_context: str = "",
        previous_greeting: str = "",
    ) -> str: ...

    async def generate_styled_announcement(
        self,
        *,
        directive: str,
        tone: str = "neutral",
        zone_display_name: str = "",
        snapshot_jpeg: bytes | None = None,
        environment_context: str = "",
        extra_context: str = "",
        llm_model_override: str | None = None,
    ) -> str: ...

    async def synthesize_greeting_pcm24k(self, text: str | None = None) -> bytes: ...

    async def stream_tts_clause(
        self,
        text: str,
        *,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        on_tts_clause_start: Callable[[str, int], None] | None = None,
        instructions_override: str | None = None,
        voice_override: str | None = None,
        atempo_override: float | None = None,
        supports_instructions_override: bool | None = None,
        tts_model_override: str | None = None,
    ) -> bool: ...

    async def run_live_vision_greeting(
        self,
        *,
        ctx: LoomSessionContext,
        snapshot_jpeg: bytes | None,
        person_detected: bool,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        on_tts_clause_start: Callable[[str, int], None] | None = None,
    ) -> LoomTurnResult: ...

    async def prefill_session_context(
        self,
        *,
        ctx: LoomSessionContext,
        snapshot_jpeg: bytes | None = None,
    ) -> None: ...

    async def transcribe_pcm16_16k(self, pcm16_16k: bytes) -> tuple[str, float]: ...

    async def refresh_visual_summary(
        self,
        *,
        ctx: LoomSessionContext,
        snapshot_jpeg: bytes,
    ) -> str: ...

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
    ) -> LoomTurnResult: ...

    async def run_agent_event(
        self,
        *,
        ctx: LoomSessionContext,
        event_text: str,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        on_tts_clause_start: Callable[[str, int], None] | None = None,
        on_notification: Callable[[OccupantNotification], None] | None = None,
        allow_tools: bool = True,
    ) -> LoomTurnResult: ...

    async def run_standby_smalltalk_checkin(
        self,
        *,
        ctx: LoomSessionContext,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        on_tts_clause_start: Callable[[str, int], None] | None = None,
    ) -> LoomTurnResult: ...

    async def run_closing_goodbye(
        self,
        *,
        ctx: LoomSessionContext,
        reason: str,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        on_tts_clause_start: Callable[[str, int], None] | None = None,
    ) -> LoomTurnResult: ...

    async def aclose(self) -> None: ...
