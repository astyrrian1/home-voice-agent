from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any

from .aec import WarmAecWorkerPool, WebRtcApmClient
from .barge_in import (
    CompletedVisitorTurn,
    FullDuplexBargeInController,
)
from .eou import (
    EndOfUtterancePolicy,
    HeuristicEndOfUtterancePolicy,
    RecognitionObservation,
)
from .loom_engine import (
    MAX_TTS_CHARS,
    LoomSessionContext,
    OccupantNotification,
    compute_adaptive_tts_hold,
    sanitize_tts_text,
)
from .loom_text import (
    QWEN_BLOCK2_GATE_FRAMES,
    adapt_omni_system_prompt,
    is_qwen3_omni_model,
    resolve_tts_tone_routing,
    sanitize_tts_instructions,
)
from .metrics import AgentMetrics
from .observability import EventBus
from .ports import HomePlatform, MediaTransport, VoiceEngine
from .prompts import build_system_prompt, load_prompt_catalog
from .settings import Settings
from .speaker_queue import DoorbellSpeakerQueue
from .triggers import DoorbellTriggerFilter
from .vad import SpeechProbabilityGate, try_create_silero_vad_gate
from .zones import DEFAULT_ZONE_ID, VoiceZoneConfig, load_zones_config

LOGGER = logging.getLogger(__name__)

_ANNOUNCE_TONE_INSTRUCTIONS: dict[str, str] = {
    "firm": "Speak in a deep, calm, authoritative voice — firm and unmistakable, never yelling.",
    "friendly": "Speak warmly, cheerfully, and briskly like a welcoming host.",
}


@dataclass(frozen=True)
class AnnounceResult:
    ok: bool
    zone_id: str
    announce_id: str | None = None
    spoken_text: str = ""
    detail: str = ""


@dataclass
class _ActiveDoorSession:
    session_id: str
    trigger_event_id: str
    zone: VoiceZoneConfig
    bridge: MediaTransport
    context: LoomSessionContext
    aec: WebRtcApmClient
    speaker_queue: DoorbellSpeakerQueue
    barge_in: FullDuplexBargeInController
    started_at: float = 0.0
    last_activity_at: float = 0.0
    playback_empty_since: float | None = None
    loop_task: asyncio.Task[None] | None = None
    prefill_task: asyncio.Task[None] | None = None
    refresh_task: asyncio.Task[None] | None = None
    turn_task: asyncio.Task[None] | None = None
    turn_start_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    eou_peek_task: asyncio.Task[None] | None = None
    eou_peek_count: int = 0
    eou_last_peek_key: tuple[int, int] = (-1, -1)
    live_transcript_enabled: bool = False
    live_transcript_lines: deque[str] = field(default_factory=lambda: deque(maxlen=24))
    session_notification_sent: bool = False
    visitor_spoke: bool = False
    last_visitor_summary: str = ""
    owner_took_over: bool = False
    consecutive_silence_ticks: int = 0
    cumulative_silence_seconds: float = 0.0
    porch_empty_event_sent: bool = False
    door_winddown_task: asyncio.Task[None] | None = None


class DoorbellOrchestrator:
    """Single-owner full-duplex doorbell conversation coordinator."""

    def __init__(
        self,
        *,
        settings: Settings,
        ha: HomePlatform,
        loom: VoiceEngine,
        go2rtc: MediaTransport,
        metrics: AgentMetrics | None = None,
        event_bus: EventBus | None = None,
        eou_policy: EndOfUtterancePolicy | None = None,
        aec_factory: Callable[[], WebRtcApmClient] | None = None,
        aec_pool: WarmAecWorkerPool | None = None,
        mic_stream_factory: Callable[[], AsyncIterator[bytes]] | None = None,
        readiness_verifier: Callable[[], Awaitable[bool]] | None = None,
        silero_vad: SpeechProbabilityGate | None = None,
        zones: tuple[VoiceZoneConfig, ...] | list[VoiceZoneConfig] | None = None,
        zone_bridges: Mapping[str, MediaTransport] | None = None,
    ) -> None:
        self.settings = settings
        self.ha = ha
        self.loom = loom
        self.go2rtc = go2rtc
        self.metrics = metrics
        self.event_bus = (
            event_bus if event_bus is not None else EventBus(event_log_path=settings.event_log_path)
        )
        self._eou_policy: EndOfUtterancePolicy = (
            eou_policy if eou_policy is not None else HeuristicEndOfUtterancePolicy()
        )
        self._aec_pool = aec_pool
        self._aec_factory = aec_factory or (
            lambda: WebRtcApmClient(
                command=settings.aec_worker_command,
                stream_delay_ms=settings.aec_stream_delay_ms,
                require_native_engine=settings.aec_require_native_engine,
            )
        )
        self._custom_mic_stream_factory = mic_stream_factory
        self._mic_stream_factory = mic_stream_factory or go2rtc.iter_mic_pcm16_16k
        self._readiness_verifier = readiness_verifier
        self._silero_vad = silero_vad
        if self._silero_vad is None and aec_factory is None and settings.silero_vad_enabled:
            self._silero_vad = try_create_silero_vad_gate(enabled=True)
        resolved_zones = tuple(zones) if zones is not None else load_zones_config(settings)
        if not resolved_zones:
            raise ValueError("At least one voice zone must be configured")
        self._zones: dict[str, VoiceZoneConfig] = {z.zone_id: z for z in resolved_zones}
        self.default_zone_id: str = (
            DEFAULT_ZONE_ID if DEFAULT_ZONE_ID in self._zones else resolved_zones[0].zone_id
        )
        self._zone_bridges: dict[str, MediaTransport] = dict(zone_bridges or {})
        self._zone_bridges.setdefault(self.default_zone_id, go2rtc)
        self._zone_door_open: dict[str, bool] = {}

        self.trigger_filter = DoorbellTriggerFilter(
            camera_name=settings.frigate_camera_name,
            min_person_area=settings.frigate_min_person_area,
            min_dwell_seconds=settings.frigate_min_person_dwell_seconds,
            cooldown_seconds=settings.frigate_cooldown_seconds,
        )

        self._cached_greeting_text: str = ""
        self._cached_greeting_pcm24k: bytes = b""
        self._active: _ActiveDoorSession | None = None
        self._teardown_future: asyncio.Future[None] | None = None
        self._teardown_session_id: str | None = None
        self._duplex_swapping: bool = False
        self._session_lock = asyncio.Lock()
        self._announce_lock = asyncio.Lock()
        self._recent_announce_ids: dict[str, tuple[float, AnnounceResult]] = {}
        self._duplex_idle_event = asyncio.Event()
        self._duplex_idle_event.set()
        self._announce_active_zone_id: str | None = None
        self._announce_cancel_event: asyncio.Event | None = None
        self._announce_done_event = asyncio.Event()
        self._announce_done_event.set()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        self.ha.on_door_opened = self.handle_door_opened
        self.ha.on_ai_disabled = self.handle_ai_disabled
        self.ha.on_button_pressed = self._on_ha_button_callback
        self.ha.on_owner_action = self.handle_owner_action

    @property
    def active_session_id(self) -> str | None:
        return self._active.session_id if self._active is not None else None

    @property
    def active_zone_id(self) -> str | None:
        return self._active.zone.zone_id if self._active is not None else None

    def list_zones(self) -> tuple[VoiceZoneConfig, ...]:
        return tuple(self._zones.values())

    def resolve_zone(self, zone_id: str | None = None) -> VoiceZoneConfig:
        if zone_id is None or not zone_id.strip():
            return self._zones[self.default_zone_id]
        clean = zone_id.strip()
        if clean not in self._zones:
            raise KeyError(f"Unknown zone_id: {clean!r}")
        return self._zones[clean]

    def _bridge_for_zone(self, zone: VoiceZoneConfig) -> MediaTransport:
        return self._zone_bridges.get(zone.zone_id, self.go2rtc)

    def _uses_default_door_sensor(self, zone: VoiceZoneConfig) -> bool:
        if zone.zone_id == self.default_zone_id:
            return True
        if not zone.ha_door_sensor_entity:
            return False
        return zone.ha_door_sensor_entity == self.settings.ha_door_sensor_entity

    def _uses_default_camera(self, zone: VoiceZoneConfig) -> bool:
        if zone.zone_id == self.default_zone_id:
            return True
        if not zone.ha_camera_entity:
            return False
        return zone.ha_camera_entity == self.settings.ha_camera_entity

    def _current_active(self) -> _ActiveDoorSession | None:
        return self._active

    def _is_duplex_swapping(self) -> bool:
        return self._duplex_swapping

    def _is_ai_enabled(self) -> bool:
        return self.ha.ai_enabled

    def _prune_announce_dedupe(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._recent_announce_ids.items() if exp <= now]
        for k in expired:
            del self._recent_announce_ids[k]

    def _lookup_duplicate_announce(self, event_id: str) -> AnnounceResult | None:
        if not event_id:
            return None
        now = time.monotonic()
        self._prune_announce_dedupe(now)
        hit = self._recent_announce_ids.get(event_id)
        if hit is None:
            return None
        _, prev = hit
        return AnnounceResult(
            ok=True,
            zone_id=prev.zone_id,
            announce_id=prev.announce_id,
            spoken_text=prev.spoken_text,
            detail="duplicate_event_id",
        )

    def _record_announce_id(self, event_id: str, result: AnnounceResult) -> None:
        if not event_id or not result.ok:
            return
        now = time.monotonic()
        self._prune_announce_dedupe(now)
        while len(self._recent_announce_ids) >= 256:
            oldest_key = next(iter(self._recent_announce_ids))
            del self._recent_announce_ids[oldest_key]
        self._recent_announce_ids[event_id] = (now + 300.0, result)

    def _is_door_open_for_zone(self, zone: VoiceZoneConfig) -> bool:
        if self._uses_default_door_sensor(zone):
            return self.ha.door_open
        return self._zone_door_open.get(zone.zone_id, False)

    def _is_door_blocking_zone(self, zone: VoiceZoneConfig) -> bool:
        if self._uses_default_door_sensor(zone):
            return self.ha.is_door_blocking_triggers()
        return self._zone_door_open.get(zone.zone_id, False)

    def _can_start_session_for_zone(self, zone: VoiceZoneConfig) -> bool:
        return self.ha.ai_enabled and not self._is_door_blocking_zone(zone)

    def _can_continue_session_for_zone(self, zone: VoiceZoneConfig) -> bool:
        return self.ha.ai_enabled and not self._is_door_open_for_zone(zone)

    def _load_zone_prompt_overlay(self, zone: VoiceZoneConfig) -> str:
        if zone.prompt_overlay_path is None:
            return ""
        try:
            return zone.prompt_overlay_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            LOGGER.warning(
                "Failed reading prompt overlay for zone %s (%s): %s",
                zone.zone_id,
                zone.prompt_overlay_path,
                exc,
            )
            return ""

    def debug_snapshot(self) -> dict[str, Any]:
        active = self._active
        bridge = active.bridge if active is not None else self.go2rtc
        return {
            "passive_mode": self.settings.passive_mode,
            "active_session_id": active.session_id if active is not None else None,
            "active_zone_id": active.zone.zone_id if active is not None else None,
            "ai_enabled": self.ha.ai_enabled,
            "door_open": self.ha.door_open,
            "door_cooldown_remaining_seconds": round(self.ha.door_cooldown_remaining_seconds(), 2),
            "door_blocking_triggers": self.ha.is_door_blocking_triggers(),
            "occupants_home_count": self.ha.occupants_home_count,
            **bridge.describe_streams(),
            "greeting_cached_bytes": len(self._cached_greeting_pcm24k),
            "greeting_cached_text": self._cached_greeting_text,
            "speaking_active": active.barge_in.speaking_active if active is not None else False,
            "generation_id": active.barge_in.generation_id if active is not None else 0,
            "queued_speaker_frames": active.speaker_queue.queued_frames
            if active is not None
            else 0,
            "active_person_ids_count": len(self.trigger_filter.active_person_ids),
            "aec_delay_ms": self.metrics.last_aec_delay_ms if self.metrics is not None else 0,
            "aec_divergent_filter_fraction": (
                self.metrics.last_aec_divergent_filter_fraction if self.metrics is not None else 0.0
            ),
            "visual_summary": active.context.visual_summary if active is not None else "",
            "environment_context": self.ha.build_environment_context_note(),
            "notified_occupants": active.context.notified_occupants
            if active is not None
            else False,
            "recent_turns": (
                [
                    {"role": m.get("role"), "content": m.get("content")}
                    for m in active.context.messages[1:]
                    if isinstance(m.get("content"), str)
                ][-6:]
                if active is not None
                else []
            ),
        }

    async def warm_greeting_cache(
        self,
        *,
        max_attempts: int = 5,
        initial_backoff_seconds: float = 0.5,
        force: bool = False,
    ) -> None:
        """Warm (or rotate) the greeting text + PCM cache with bounded retry."""
        if (
            self.settings.passive_mode
            or self.settings.live_vision_greeting
            or (not force and self._cached_greeting_pcm24k)
        ):
            return
        backoff = max(0.0, float(initial_backoff_seconds))
        attempts = max(1, int(max_attempts))
        for attempt in range(1, attempts + 1):
            try:
                if self.settings.greeting_text.strip():
                    target_text = self.settings.greeting_text.strip()
                else:
                    target_text = (
                        await self.loom.generate_greeting_text(
                            environment_context=self.ha.build_environment_context_note(),
                            previous_greeting=self._cached_greeting_text,
                        )
                        or self.settings.resolved_greeting_text()
                    )
                pcm = await self.loom.synthesize_greeting_pcm24k(text=target_text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.warning(
                    "Greeting cache warm attempt %d/%d failed (%s)",
                    attempt,
                    attempts,
                    exc,
                )
                if attempt < attempts and backoff > 0.0:
                    await asyncio.sleep(backoff)
                    backoff = min(10.0, backoff * 2.0)
                continue
            if pcm:
                self._cached_greeting_text = target_text
                self._cached_greeting_pcm24k = pcm
                LOGGER.info(
                    "Warmed greeting cache (%d bytes on attempt %d): %r",
                    len(pcm),
                    attempt,
                    target_text,
                )
                return
            if attempt < attempts and backoff > 0.0:
                await asyncio.sleep(backoff)
                backoff = min(10.0, backoff * 2.0)

    async def _on_ha_button_callback(self, event_id: str) -> None:
        await self.handle_button_press(event_id=event_id)

    async def handle_person_detected_detailed(
        self,
        *,
        event_id: str,
        area: float | None = None,
        dwell_seconds: float | None = None,
        source: str = "webhook",
        extra_context: str = "",
        zone_id: str | None = None,
    ) -> tuple[bool, str]:
        """Zone-aware person-detected trigger returning (ok, detail)."""
        zone = self.resolve_zone(zone_id)
        if self.settings.passive_mode:
            return False, "passive_mode"
        effective_area = (
            float(self.settings.frigate_min_person_area) if area is None else float(area)
        )
        effective_dwell = (
            float(self.settings.frigate_min_person_dwell_seconds)
            if dwell_seconds is None
            else float(dwell_seconds)
        )
        uses_default_door = self._uses_default_door_sensor(zone)
        decision = self.trigger_filter.evaluate_person_detected(
            event_id=event_id,
            area=effective_area,
            dwell_seconds=effective_dwell,
            ai_enabled=self.ha.ai_enabled,
            door_open=self._is_door_open_for_zone(zone),
            door_cooldown_active=self.ha.is_door_cooldown_active() if uses_default_door else False,
            source=source,
        )
        if decision is None:
            return False, "person_filtered"
        return await self._start_duplex_session(
            zone=zone,
            trigger_reason=decision.reason,
            trigger_event_id=decision.event_id,
            extra_context=extra_context,
        )

    async def handle_person_detected(
        self,
        *,
        event_id: str,
        area: float | None = None,
        dwell_seconds: float | None = None,
        source: str = "webhook",
        extra_context: str = "",
        zone_id: str | None = None,
    ) -> bool:
        """Generic person-detected trigger usable by any NVR, camera webhook, or MQTT bridge."""
        ok, _ = await self.handle_person_detected_detailed(
            event_id=event_id,
            area=area,
            dwell_seconds=dwell_seconds,
            source=source,
            extra_context=extra_context,
            zone_id=zone_id,
        )
        return ok

    async def handle_person_departed(
        self,
        *,
        event_id: str,
        source: str = "webhook",
        zone_id: str | None = None,
    ) -> bool:
        """Generic person-departed trigger for any NVR or webhook source."""
        zone = self.resolve_zone(zone_id)
        if self.settings.passive_mode:
            return False
        decision = self.trigger_filter.evaluate_person_departed(event_id=event_id, source=source)
        if decision is None:
            return False
        active = self._active
        matched = (
            active is not None
            and active.zone.zone_id == zone.zone_id
            and active.trigger_event_id == f"{source}:{decision.event_id}"
        )
        self.event_bus.emit(
            "person_departed",
            session_id=active.session_id if matched and active is not None else None,
            zone_id=zone.zone_id,
            data={
                "event_id": decision.event_id,
                "source": source,
                "had_active_session": matched,
            },
        )
        if matched:
            await self.stop_active_session(reason="person_departed")
            return True
        return False

    async def handle_frigate_event(self, payload: dict[str, Any]) -> bool:
        if self.settings.passive_mode:
            return False
        zone = self.resolve_zone(None)
        door_open = self.ha.door_open
        cooldown_active = self.ha.is_door_cooldown_active()
        decision = self.trigger_filter.evaluate_frigate_event(
            payload,
            ai_enabled=self.ha.ai_enabled,
            door_open=door_open,
            door_cooldown_active=cooldown_active,
        )
        if decision is None:
            return False
        if decision.kind == "person_departed":
            active = self._active
            matched = (
                active is not None
                and active.trigger_event_id == f"frigate:{decision.event_id}"
            )
            self.event_bus.emit(
                "person_departed",
                session_id=active.session_id if matched and active is not None else None,
                zone_id=zone.zone_id,
                data={
                    "event_id": decision.event_id,
                    "source": "frigate",
                    "had_active_session": matched,
                },
            )
            if matched:
                await self.stop_active_session(reason="person_departed")
            return False
        ok, _ = await self._start_duplex_session(
            zone=zone,
            trigger_reason=decision.reason,
            trigger_event_id=decision.event_id,
        )
        return ok

    async def handle_button_press_detailed(
        self,
        *,
        event_id: str,
        extra_context: str = "",
        zone_id: str | None = None,
    ) -> tuple[bool, str]:
        zone = self.resolve_zone(zone_id)
        if self.settings.passive_mode or self._is_door_blocking_zone(zone):
            return False, "ring_ignored"
        decision = self.trigger_filter.evaluate_button_press(
            event_id=event_id,
            ai_enabled=self.ha.ai_enabled,
        )
        if decision is None or self._is_door_blocking_zone(zone):
            return False, "ring_ignored"
        if self._active is not None and self._active.zone.zone_id == zone.zone_id:
            if self._active.eou_peek_task is not None and not self._active.eou_peek_task.done():
                self._active.eou_peek_task.cancel()
            self._active.barge_in.cancel_active_generation()
            return True, "ring_accepted"
        return await self._start_duplex_session(
            zone=zone,
            trigger_reason=decision.reason,
            trigger_event_id=decision.event_id,
            extra_context=extra_context,
        )

    async def handle_button_press(
        self,
        *,
        event_id: str,
        extra_context: str = "",
        zone_id: str | None = None,
    ) -> bool:
        ok, _ = await self.handle_button_press_detailed(
            event_id=event_id,
            extra_context=extra_context,
            zone_id=zone_id,
        )
        return ok

    async def start_session(
        self,
        *,
        zone_id: str | None = None,
        trigger_reason: str = "api_session",
        event_id: str | None = None,
        extra_context: str = "",
    ) -> tuple[bool, str]:
        """Explicitly start a duplex session on a zone (subject to priority arbitration)."""
        zone = self.resolve_zone(zone_id)
        if self.settings.passive_mode:
            return False, "passive_mode"
        ev_id = (event_id or "").strip() or f"{zone.zone_id}:{time.time_ns()}"
        return await self._start_duplex_session(
            zone=zone,
            trigger_reason=trigger_reason,
            trigger_event_id=ev_id,
            extra_context=extra_context,
        )

    async def stop_session_by_id(
        self,
        session_id: str,
        *,
        reason: str = "external_stop",
    ) -> bool:
        """Stop the active session only if its session_id matches."""
        active = self._active
        if active is None or not session_id or active.session_id != session_id:
            return False
        await self.stop_active_session(reason=reason, expected_session_id=session_id)
        return True

    async def handle_door_state_change(
        self,
        *,
        is_open: bool,
        zone_id: str | None = None,
    ) -> None:
        """Update door state for the target zone; default zone delegates to HomePlatform."""
        zone = self.resolve_zone(zone_id)
        if self._uses_default_door_sensor(zone):
            await self.ha.set_door_open(is_open)
            return
        prev_open = self._zone_door_open.get(zone.zone_id, False)
        self._zone_door_open[zone.zone_id] = bool(is_open)
        active = self._active
        if is_open:
            had_active = active is not None and active.zone.zone_id == zone.zone_id
            if not prev_open:
                self.event_bus.emit(
                    "door_opened",
                    session_id=active.session_id if had_active and active is not None else None,
                    zone_id=zone.zone_id,
                    data={
                        "source": "door_sensor",
                        "had_active_session": had_active,
                    },
                )
            if had_active and active is not None:
                await self.stop_active_session(
                    reason="zone_door_opened",
                    expected_session_id=active.session_id,
                )

    async def announce(
        self,
        *,
        zone_id: str | None = None,
        mode: str = "verbatim",
        text: str | None = None,
        directive: str | None = None,
        tone: str = "neutral",
        instructions: str = "",
        include_snapshot: bool = False,
        if_busy: str = "skip",
        context: str = "",
        event_id: str | None = None,
        wait_timeout_seconds: float = 15.0,
    ) -> AnnounceResult:
        """Play a serialized one-way TTS announcement on a zone speaker (zero mic/AEC/VAD)."""
        zone = self.resolve_zone(zone_id)
        if self.settings.passive_mode:
            return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="passive_mode")
        if "announce" not in zone.capabilities:
            return AnnounceResult(
                ok=False, zone_id=zone.zone_id, detail="zone_not_announce_capable"
            )
        if not self.ha.ai_enabled:
            return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="ai_disabled")

        clean_event_id = (event_id or "").strip()
        dup = self._lookup_duplicate_announce(clean_event_id)
        if dup is not None:
            return dup

        deadline = time.monotonic() + max(0.05, float(wait_timeout_seconds))
        if self._current_active() is not None or self._is_duplex_swapping():
            if if_busy != "wait":
                return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="skipped_busy")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="wait_timeout_busy")
            try:
                await asyncio.wait_for(self._duplex_idle_event.wait(), timeout=remaining)
            except TimeoutError:
                return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="wait_timeout_busy")

        async with self._announce_lock:
            dup = self._lookup_duplicate_announce(clean_event_id)
            if dup is not None:
                return dup
            if not self._is_ai_enabled():
                return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="ai_disabled")
            while self._current_active() is not None or self._is_duplex_swapping():
                if if_busy != "wait":
                    return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="skipped_busy")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return AnnounceResult(
                        ok=False, zone_id=zone.zone_id, detail="wait_timeout_busy"
                    )
                try:
                    await asyncio.wait_for(self._duplex_idle_event.wait(), timeout=remaining)
                except TimeoutError:
                    return AnnounceResult(
                        ok=False, zone_id=zone.zone_id, detail="wait_timeout_busy"
                    )

            bridge = self._bridge_for_zone(zone)
            if mode == "verbatim":
                spoken_text = sanitize_tts_text(text or "")[:MAX_TTS_CHARS]
                if not spoken_text:
                    return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="empty_text")
            elif mode == "styled":
                clean_directive = " ".join((directive or "").split()).strip()
                if not clean_directive:
                    return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="empty_directive")
                snap: bytes | None = None
                if include_snapshot:
                    snap = await self._fetch_session_snapshot_for_zone(bridge, zone)
                spoken_text = await self.loom.generate_styled_announcement(
                    directive=clean_directive,
                    tone=tone,
                    zone_display_name=zone.display_name,
                    snapshot_jpeg=snap,
                    environment_context=self.ha.build_environment_context_note(),
                    extra_context=context,
                    llm_model_override=(zone.llm_model or None),
                )
                spoken_text = sanitize_tts_text(spoken_text)[:MAX_TTS_CHARS]
                if not spoken_text:
                    return AnnounceResult(
                        ok=False, zone_id=zone.zone_id, detail="empty_generated_text"
                    )
            else:
                return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="invalid_mode")

            if not self._is_ai_enabled():
                return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="ai_disabled")
            if self._current_active() is not None or self._is_duplex_swapping():
                return AnnounceResult(ok=False, zone_id=zone.zone_id, detail="skipped_busy")

            announce_id = f"ann-{uuid.uuid4().hex[:12]}"
            cancel_evt = asyncio.Event()
            self._announce_active_zone_id = zone.zone_id
            self._announce_cancel_event = cancel_evt
            self._announce_done_event.clear()

            live_backchannel = zone.aec_stream_delay_ms > 0
            queue = DoorbellSpeakerQueue(
                session_id=announce_id,
                aec=None,
                keepalive_silence=live_backchannel,
                initial_silence_preroll_seconds=(
                    self.settings.output_silence_preroll_seconds if live_backchannel else 0.0
                ),
                burst_preroll_frames=(
                    self.settings.output_burst_preroll_frames if live_backchannel else 0
                ),
                wait_for_talk_ready=live_backchannel,
                aec_render_lead_ms=0,
            )

            def _is_cancelled() -> bool:
                return (
                    not self.ha.ai_enabled
                    or self._active is not None
                    or self._duplex_swapping
                    or cancel_evt.is_set()
                )

            dialed = False
            try:
                talk_ok = await bridge.ensure_talk_drain(
                    announce_id,
                    epoch=queue.stream_epoch,
                    on_talk_ready=queue.mark_talk_ready,
                    speaker_queue=queue,
                    request_inbound_audio=False,
                )
                dialed = talk_ok
                if not talk_ok or _is_cancelled():
                    return AnnounceResult(
                        ok=False,
                        zone_id=zone.zone_id,
                        announce_id=announce_id,
                        detail="talk_drain_unavailable" if not talk_ok else "cancelled",
                    )
                catalog = load_prompt_catalog(settings=self.settings)
                tone_key = tone.strip().lower()
                tone_instructions = catalog.announce_tone_instructions.get(
                    tone_key
                ) or _ANNOUNCE_TONE_INSTRUCTIONS.get(tone_key)
                clean_instructions = sanitize_tts_instructions(instructions)
                zone_instructions = sanitize_tts_instructions(zone.tts_instructions or "")
                instructions_override: str | None = (
                    clean_instructions or tone_instructions or zone_instructions or None
                )
                supports_instructions = (
                    self.settings.loom_tts_supports_instructions
                    if zone.tts_supports_instructions is None
                    else zone.tts_supports_instructions
                )
                global_tts_model = (
                    (self.settings.loom_tts_model.strip() or self.loom.tts_model_id)
                    if self.settings.inference_backend == "loom"
                    else self.loom.tts_model_id
                )
                tts_model_overridden = bool(zone.tts_model and zone.tts_model != global_tts_model)
                voice_override, atempo_override = resolve_tts_tone_routing(
                    tone_key,
                    supports_instructions=supports_instructions,
                    tone_voices={} if tts_model_overridden else self.settings.loom_tts_tone_voices,
                    tone_atempo=self.settings.loom_tts_tone_atempo,
                    base_voice=(zone.tts_voice or None),
                    base_atempo=zone.tts_atempo,
                )
                ok = await self.loom.stream_tts_clause(
                    spoken_text,
                    generation_id=1,
                    is_cancelled=_is_cancelled,
                    on_tts_pcm24k=lambda chunk, g: queue.enqueue_pcm24k(chunk, generation_id=g),
                    instructions_override=instructions_override,
                    voice_override=voice_override,
                    atempo_override=atempo_override,
                    supports_instructions_override=zone.tts_supports_instructions,
                    tts_model_override=(zone.tts_model or None),
                )
                if not ok or _is_cancelled():
                    return AnnounceResult(
                        ok=False,
                        zone_id=zone.zone_id,
                        announce_id=announce_id,
                        spoken_text=spoken_text,
                        detail="cancelled",
                    )
                queue.flush_generation_tail(generation_id=1)
                drain_deadline = time.monotonic() + min(
                    30.0, max(1.0, len(spoken_text) * 0.12 + 3.0)
                )
                while (  # noqa: ASYNC110
                    not _is_cancelled()
                    and queue.queued_frames > 0
                    and (queue.reader_active or bridge.talk_drain_connecting)
                    and not bridge.talk_drain_failed
                    and time.monotonic() < drain_deadline
                ):
                    await asyncio.sleep(0.025)
                if _is_cancelled():
                    return AnnounceResult(
                        ok=False,
                        zone_id=zone.zone_id,
                        announce_id=announce_id,
                        spoken_text=spoken_text,
                        detail="cancelled",
                    )
                result = AnnounceResult(
                    ok=True,
                    zone_id=zone.zone_id,
                    announce_id=announce_id,
                    spoken_text=spoken_text,
                    detail="announced",
                )
                self._record_announce_id(clean_event_id, result)
                self.event_bus.emit(
                    "announce_executed",
                    zone_id=zone.zone_id,
                    correlation_id=announce_id,
                    data={
                        "announce_id": announce_id,
                        "mode": mode,
                        "tone": tone if mode == "styled" else None,
                        "chars": len(spoken_text),
                    },
                )
                return result
            finally:
                queue.close()
                if dialed:
                    with contextlib.suppress(Exception):
                        await bridge.stop_talk_drain()
                self._announce_active_zone_id = None
                self._announce_cancel_event = None
                self._announce_done_event.set()

    async def handle_owner_action(self, session_id: str, verb: str, reply_text: str = "") -> bool:
        active = self._active
        # Reject empty or mismatched session IDs so stale/spoofed actions cannot control a live session.
        if active is None or not session_id or session_id != active.session_id:
            return False
        if verb == "DOORBELL_AI_STOP":
            await self.stop_active_session(
                reason="owner_stopped",
                expected_session_id=active.session_id,
            )
            return True
        if not self._can_continue_session_for_zone(active.zone):
            return False

        owner_utterances = load_prompt_catalog(settings=self.settings).owner_action_utterances
        verbatim_reply = sanitize_tts_text(reply_text) if reply_text else ""
        if verb == "DOORBELL_AI_REPLY" and not verbatim_reply:
            return False
        fallback_utterance = owner_utterances.get(
            verb, owner_utterances.get("DOORBELL_AI_WAIT", "")
        )
        owner_event_map = {
            "DOORBELL_AI_WAIT": (
                "[Event: Household owner requested: let the visitor know someone will be right with them and ask them to wait a moment.]"
            ),
            "DOORBELL_AI_LEAVE": (
                "[Event: Household owner requested: politely let the visitor know the household is not interested, ask them to leave, and call end_session.]"
            ),
            "DOORBELL_AI_ASK_REASON": (
                "[Event: Household owner requested: ask the visitor what brings them by today.]"
            ),
        }
        owner_event_text = owner_event_map.get(verb, "")
        if not verbatim_reply and not owner_event_text and not fallback_utterance:
            return False

        # Claim owner takeover synchronously BEFORE any await so _capture_loop never slips a check-in between!
        active.owner_took_over = True
        active.live_transcript_enabled = True
        active.consecutive_silence_ticks = 0
        active.cumulative_silence_seconds = 0.0
        active.last_activity_at = time.monotonic()
        active.barge_in.cancel_active_generation()
        if active.turn_task is not None and not active.turn_task.done():
            active.turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await active.turn_task
        if active.prefill_task is not None and not active.prefill_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(active.prefill_task), timeout=0.15)
            except TimeoutError:
                active.prefill_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await active.prefill_task
        if active.turn_task is not None and not active.turn_task.done():
            active.turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await active.turn_task
        if self._active is not active or not self._can_continue_session_for_zone(active.zone):
            return False
        gen = active.barge_in.begin_assistant_turn(
            echo_active=(active.zone.aec_stream_delay_ms == 0 or active.barge_in.echo_window_active)
        )
        active.playback_empty_since = None
        active.last_activity_at = time.monotonic()
        if verbatim_reply:
            self._record_transcript_line(active, f"You: {verbatim_reply}")
            active.turn_task = asyncio.create_task(
                self._speak_owner_utterance(
                    active,
                    verbatim_reply,
                    gen,
                    end_after_speech=(verb == "DOORBELL_AI_LEAVE"),
                )
            )
        else:
            active.turn_task = asyncio.create_task(
                self._execute_agent_event(
                    active,
                    gen,
                    event_text=owner_event_text or f"[Event: Household owner requested: {verb}.]",
                    force_end_after_speech=(verb == "DOORBELL_AI_LEAVE"),
                    fallback_utterance=fallback_utterance,
                    end_reason="owner_asked_to_leave"
                    if verb == "DOORBELL_AI_LEAVE"
                    else "concierge_concluded",
                )
            )
        return True

    def _effective_tts_cushion_scale(self) -> float:
        if not self.loom.needs_vocoder_cushion:
            return 0.0
        loom_override = (
            self.settings.loom_tts_model.strip()
            if self.settings.inference_backend == "loom"
            else ""
        )
        model_lower = (loom_override or self.loom.tts_model_id).lower()
        if "0.6b" in model_lower:
            return 0.78 * self.settings.tts_vocoder_cushion_scale
        return self.settings.tts_vocoder_cushion_scale

    async def _speak_owner_utterance(
        self,
        session: _ActiveDoorSession,
        utterance: str,
        generation_id: int,
        *,
        end_after_speech: bool = False,
    ) -> None:
        effective_scale = self._effective_tts_cushion_scale()

        def _apply_hold_hint(clause_text: str, gen_id: int) -> None:
            if session.zone.aec_stream_delay_ms <= 0:
                return
            buf_frames, hold_s = compute_adaptive_tts_hold(clause_text, scale=effective_scale)
            session.speaker_queue.set_generation_hold_hint(
                generation_id=gen_id,
                buffer_frames=buf_frames,
                hold_seconds=hold_s,
            )

        try:
            await session.bridge.ensure_talk_drain(
                session.session_id,
                epoch=session.speaker_queue.stream_epoch,
                on_talk_ready=session.speaker_queue.mark_talk_ready,
                speaker_queue=session.speaker_queue,
            )
            _apply_hold_hint(utterance, generation_id)
            ok = await self.loom.stream_tts_clause(
                utterance,
                generation_id=generation_id,
                is_cancelled=lambda: (
                    self._active is not session
                    or not self._can_continue_session_for_zone(session.zone)
                    or session.barge_in.generation_id != generation_id
                ),
                on_tts_pcm24k=lambda chunk, g: session.speaker_queue.enqueue_pcm24k(
                    chunk, generation_id=g
                ),
                instructions_override=(session.zone.tts_instructions or None),
                voice_override=(session.zone.tts_voice or None),
                atempo_override=session.zone.tts_atempo,
                supports_instructions_override=session.zone.tts_supports_instructions,
                tts_model_override=(session.zone.tts_model or None),
            )
            if ok:
                session.speaker_queue.flush_generation_tail(generation_id=generation_id)
                if not session.context.messages:
                    sys_prompt = build_system_prompt(session.context, settings=self.settings)
                    if is_qwen3_omni_model(session.context.llm_model):
                        sys_prompt = adapt_omni_system_prompt(sys_prompt)
                    session.context.messages.append({"role": "system", "content": sys_prompt})
                if session.context.messages[-1]["role"] != "user":
                    session.context.messages.append(
                        {"role": "user", "content": "[Household response selected]"}
                    )
                session.context.messages.append({"role": "assistant", "content": utterance})
                LOGGER.info(
                    "Spoke owner action gen=%d on %s: %s",
                    generation_id,
                    session.session_id,
                    self._format_log_text(utterance),
                )
                self.event_bus.emit(
                    "owner_utterance_completed",
                    session_id=session.session_id,
                    turn_id=generation_id,
                    zone_id=session.zone.zone_id,
                    data={
                        "end_after_speech": end_after_speech,
                        "chars": len(utterance),
                    },
                )
                if (
                    end_after_speech
                    and self._active is session
                    and session.barge_in.generation_id == generation_id
                ):
                    await self._drain_closing_utterance(session, generation_id)
                    if self._active is session and session.barge_in.generation_id == generation_id:
                        await self.stop_active_session(reason="owner_asked_to_leave")
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Owner action speech failed in session %s", session.session_id)
        finally:
            if (
                session.barge_in.generation_id == generation_id
                and not self._is_speaker_queue_draining(session)
                and (
                    (session.zone.aec_stream_delay_ms == 0 and not session.zone.half_duplex_mode)
                    or not session.barge_in.echo_window_active
                )
            ):
                session.barge_in.finish_assistant_playback()

    async def handle_ai_disabled(self) -> None:
        """Immediately halt active capture, talk stream, and notifications if AI toggle turns off."""
        if self._announce_cancel_event is not None:
            self._announce_cancel_event.set()
        for task in list(self._bg_tasks):
            if not task.done():
                task.cancel()
        if (
            self._active is not None
            and self._active.door_winddown_task is not None
            and not self._active.door_winddown_task.done()
        ):
            self._active.door_winddown_task.cancel()
        await self.stop_active_session(reason="ai_disabled")

    def _should_wind_down_on_door_open(self, session: _ActiveDoorSession) -> bool:
        return (
            self._active is session
            and self.ha.ai_enabled
            and self.settings.door_open_winddown_timeout_seconds > 0.0
            and not session.bridge.talk_drain_failed
            and session.speaker_queue.talk_ready
            and (session.visitor_spoke or session.context.notified_occupants)
        )

    async def _door_open_winddown_and_stop(self, session: _ActiveDoorSession) -> None:
        try:
            if self._should_wind_down_on_door_open(session):
                session.context.door_state = "open"
                timeout_s = self.settings.door_open_winddown_timeout_seconds
                await self._speak_closing_goodbye(
                    session,
                    reason="front_door_opened",
                    allow_when_door_open=True,
                    timeout_seconds=timeout_s,
                    first_audio_timeout_seconds=min(1.2, timeout_s),
                )
        finally:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    asyncio.shield(
                        self.stop_active_session(
                            reason="front_door_opened",
                            expected_session_id=session.session_id,
                        )
                    ),
                    timeout=self.settings.door_open_shutdown_deadline_seconds,
                )

    async def handle_door_opened(self) -> None:
        """Gently wind down an active conversation on door open, then release mic/speaker."""
        self.trigger_filter.suppress_currently_active_persons()
        session = self._active
        default_zone_id = self.resolve_zone(None).zone_id
        if session is None and (self._teardown_future is None or self._teardown_future.done()):
            self.event_bus.emit(
                "door_opened",
                zone_id=default_zone_id,
                data={"source": "door_sensor", "had_active_session": False},
            )
            return
        if session is not None and not self._uses_default_door_sensor(session.zone):
            self.event_bus.emit(
                "door_opened",
                zone_id=default_zone_id,
                data={"source": "door_sensor", "had_active_session": False},
            )
            return
        if session is not None:
            if session.door_winddown_task is None:
                self.event_bus.emit(
                    "door_opened",
                    session_id=session.session_id,
                    zone_id=session.zone.zone_id,
                    data={"source": "door_sensor", "had_active_session": True},
                )
                session.door_winddown_task = asyncio.create_task(
                    self._door_open_winddown_and_stop(session)
                )
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(session.door_winddown_task)
            return
        self.event_bus.emit(
            "door_opened",
            zone_id=default_zone_id,
            data={"source": "door_sensor", "had_active_session": False},
        )
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(
                asyncio.shield(self.stop_active_session(reason="front_door_opened")),
                timeout=self.settings.door_open_shutdown_deadline_seconds,
            )

    def mark_greeting_playback_finished_for_test(self) -> None:
        if self._active is not None:
            self._active.barge_in.finish_assistant_playback()

    async def _acquire_aec(self, *, stream_delay_ms: int | None = None) -> WebRtcApmClient:
        if self._aec_pool is not None:
            return await self._aec_pool.acquire(stream_delay_ms=stream_delay_ms)
        aec = self._aec_factory()
        await aec.start()
        if stream_delay_ms is not None and getattr(aec, "stream_delay_ms", None) != stream_delay_ms:
            await aec.reset(stream_delay_ms=stream_delay_ms)
        return aec

    async def _release_aec(self, aec: WebRtcApmClient) -> None:
        if self._aec_pool is not None:
            await self._aec_pool.release(aec)
            return
        await aec.stop()

    def _can_start_session(self) -> bool:
        return self._can_start_session_for_zone(self.resolve_zone(None))

    def _can_continue_session(self) -> bool:
        return self._can_continue_session_for_zone(self.resolve_zone(None))

    async def _start_session_if_idle(
        self,
        *,
        trigger_reason: str,
        trigger_event_id: str,
        extra_context: str = "",
    ) -> bool:
        ok, _ = await self._start_duplex_session(
            zone=self.resolve_zone(None),
            trigger_reason=trigger_reason,
            trigger_event_id=trigger_event_id,
            extra_context=extra_context,
        )
        return ok

    async def _start_duplex_session(
        self,
        *,
        zone: VoiceZoneConfig,
        trigger_reason: str,
        trigger_event_id: str,
        extra_context: str = "",
    ) -> tuple[bool, str]:
        if self.settings.passive_mode:
            return False, "blocked"
        if not self._can_start_session_for_zone(zone):
            self.event_bus.emit(
                "session_rejected",
                zone_id=zone.zone_id,
                data={"reason": "blocked", "trigger_reason": trigger_reason},
            )
            return False, "blocked"
        if "duplex" not in zone.capabilities:
            self.event_bus.emit(
                "session_rejected",
                zone_id=zone.zone_id,
                data={"reason": "zone_not_duplex_capable", "trigger_reason": trigger_reason},
            )
            return False, "zone_not_duplex_capable"
        if self._readiness_verifier is not None and not await self._readiness_verifier():
            LOGGER.error("Refusing to start doorbell session: Loom/AEC provenance check failed")
            self.event_bus.emit(
                "session_rejected",
                zone_id=zone.zone_id,
                data={"reason": "not_ready", "trigger_reason": trigger_reason},
            )
            return False, "not_ready"

        preempted = False
        async with self._session_lock:
            if self._teardown_future is not None and not self._teardown_future.done():
                await asyncio.shield(self._teardown_future)
            if self._active is not None:
                active_zone = self._active.zone
                active_sid = self._active.session_id
                if zone.priority > active_zone.priority:
                    LOGGER.info(
                        "Preempting active zone %s (priority=%d) for zone %s (priority=%d)",
                        active_zone.zone_id,
                        active_zone.priority,
                        zone.zone_id,
                        zone.priority,
                    )
                    self._duplex_swapping = True
                    self._duplex_idle_event.clear()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(
                            asyncio.shield(
                                self.stop_active_session(
                                    reason="preempted_by_higher_priority_zone",
                                    expected_session_id=active_sid,
                                )
                            ),
                            timeout=2.0,
                        )
                    if self._current_active() is not None:
                        self._duplex_swapping = False
                        self.event_bus.emit(
                            "session_rejected",
                            session_id=active_sid,
                            zone_id=zone.zone_id,
                            data={
                                "reason": "preemption_timeout",
                                "trigger_reason": trigger_reason,
                                "active_session_id": active_sid,
                            },
                        )
                        return False, "preemption_timeout"
                    self.event_bus.emit(
                        "zone_preempted",
                        session_id=active_sid,
                        zone_id=zone.zone_id,
                        data={
                            "preempted_zone_id": active_zone.zone_id,
                            "preempted_session_id": active_sid,
                            "new_zone_id": zone.zone_id,
                        },
                    )
                    preempted = True
                else:
                    self.event_bus.emit(
                        "session_rejected",
                        session_id=active_sid,
                        zone_id=zone.zone_id,
                        data={
                            "reason": "busy_higher_or_equal_priority",
                            "trigger_reason": trigger_reason,
                            "active_session_id": active_sid,
                        },
                    )
                    return False, "busy_higher_or_equal_priority"

            try:
                return await self._admit_duplex_session_locked(
                    zone=zone,
                    trigger_reason=trigger_reason,
                    trigger_event_id=trigger_event_id,
                    extra_context=extra_context,
                    preempted=preempted,
                )
            finally:
                self._duplex_swapping = False
                if self._current_active() is None:
                    self._duplex_idle_event.set()

    async def _admit_duplex_session_locked(
        self,
        *,
        zone: VoiceZoneConfig,
        trigger_reason: str,
        trigger_event_id: str,
        extra_context: str,
        preempted: bool,
    ) -> tuple[bool, str]:
        if not self._can_start_session_for_zone(zone):
            return False, "blocked"

        if (
            self._announce_active_zone_id == zone.zone_id
            and self._announce_cancel_event is not None
        ):
            self._announce_cancel_event.set()
            try:
                await asyncio.wait_for(self._announce_done_event.wait(), timeout=2.0)
            except TimeoutError:
                LOGGER.warning(
                    "Refusing to start duplex session on %s: active announce failed to release bridge",
                    zone.zone_id,
                )
                return False, "announce_teardown_timeout"

        session_id = f"door-{uuid.uuid4().hex[:12]}"
        bridge = self._bridge_for_zone(zone)
        aec = await self._acquire_aec(stream_delay_ms=zone.aec_stream_delay_ms)
        if not self._can_start_session_for_zone(zone):
            await self._release_aec(aec)
            return False, "blocked"

        if self._silero_vad is not None:
            self._silero_vad.reset()

        def _on_barge_in(new_gen_id: int) -> None:
            dropped = queue.flush_stale(min_generation_id=new_gen_id)
            if self.metrics is not None:
                self.metrics.barge_ins_total += 1
            LOGGER.info(
                "Full-duplex barge-in on %s -> gen=%d (flushed %d queued speaker frames)",
                session_id,
                new_gen_id,
                dropped,
            )

        def _on_external_cancel(new_gen_id: int) -> None:
            dropped = queue.flush_stale(min_generation_id=new_gen_id)
            LOGGER.info(
                "Cancelled speaker generation on %s -> gen=%d (flushed %d queued speaker frames)",
                session_id,
                new_gen_id,
                dropped,
            )

        barge_in = FullDuplexBargeInController(
            onset_confirm_ms=self.settings.barge_in_onset_confirm_ms,
            end_silence_ms=self.settings.end_silence_ms,
            barge_in_min_rms=self.settings.barge_in_min_rms,
            render_echo_rms_ratio=self.settings.barge_in_render_echo_rms_ratio,
            silero_vad=self._silero_vad,
            silero_vad_threshold=self.settings.silero_vad_threshold,
            half_duplex_mode=zone.half_duplex_mode,
            on_barge_in=_on_barge_in,
            on_external_cancel=_on_external_cancel,
        )
        live_backchannel = zone.aec_stream_delay_ms > 0
        queue = DoorbellSpeakerQueue(
            session_id=session_id,
            aec=aec,
            keepalive_silence=live_backchannel,
            initial_silence_preroll_seconds=(
                self.settings.output_silence_preroll_seconds if live_backchannel else 0.0
            ),
            burst_preroll_frames=(
                self.settings.output_burst_preroll_frames if live_backchannel else 0
            ),
            jitter_buffer_frames=(
                QWEN_BLOCK2_GATE_FRAMES
                if (live_backchannel and self._effective_tts_cushion_scale() > 0.0)
                else 0
            ),
            wait_for_talk_ready=live_backchannel,
            aec_render_lead_ms=(zone.aec_render_lead_ms if live_backchannel else 0),
            on_speech_frame_rendered=lambda rms: barge_in.set_echo_window_active(
                True, render_rms=rms
            ),
        )
        base_env = self.ha.build_environment_context_note()
        clean_extra = " ".join((extra_context or "").split()).strip()[:300]
        full_env = f"{base_env} {clean_extra}".strip() if clean_extra else base_env
        ctx = LoomSessionContext(
            session_id=session_id,
            zone_id=zone.zone_id,
            prompt_overlay_text=self._load_zone_prompt_overlay(zone),
            llm_model=zone.llm_model or "",
            tts_model=zone.tts_model or "",
            tts_voice=zone.tts_voice or "",
            tts_instructions=sanitize_tts_instructions(zone.tts_instructions or ""),
            tts_atempo=zone.tts_atempo,
            tts_supports_instructions=zone.tts_supports_instructions,
            occupants_home_count=self.ha.occupants_home_count,
            door_state="closed",
            trigger_reason=trigger_reason,
            environment_context=full_env,
        )
        session = _ActiveDoorSession(
            session_id=session_id,
            trigger_event_id=trigger_event_id,
            zone=zone,
            bridge=bridge,
            context=ctx,
            aec=aec,
            speaker_queue=queue,
            barge_in=barge_in,
            started_at=time.monotonic(),
            last_activity_at=time.monotonic(),
        )
        self._active = session
        self._duplex_idle_event.clear()

        try:
            gen1 = barge_in.begin_assistant_turn()
            if self.settings.live_vision_greeting:
                session.turn_task = asyncio.create_task(
                    self._run_live_vision_greeting(session, gen1)
                )
            elif self._cached_greeting_pcm24k and not zone.tts_model and not zone.tts_voice:
                queue.enqueue_pcm24k(self._cached_greeting_pcm24k, generation_id=gen1)
                queue.flush_generation_tail(generation_id=gen1)
            else:
                session.turn_task = asyncio.create_task(self._stream_live_greeting(session, gen1))
            talk_ok = await bridge.ensure_talk_drain(
                session_id,
                epoch=queue.stream_epoch,
                on_talk_ready=queue.mark_talk_ready,
                speaker_queue=queue,
            )
            if (
                not talk_ok
                or self._active is not session
                or not self._can_start_session_for_zone(zone)
            ):
                was_active = self._active is session
                if was_active:
                    self._active = None
                    self._duplex_idle_event.set()
                if session.turn_task is not None:
                    session.turn_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await session.turn_task
                queue.close()
                if was_active:
                    await bridge.stop_talk_drain()
                    await self._release_aec(aec)
                return False, "talk_drain_failed"
        except Exception:
            was_active = self._active is session
            if was_active:
                self._active = None
                self._duplex_idle_event.set()
            if session.turn_task is not None:
                session.turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await session.turn_task
            queue.close()
            if was_active:
                await self._release_aec(aec)
            raise

        if self.metrics is not None:
            self.metrics.sessions_total += 1
            self.metrics.active_sessions = 1
        LOGGER.info(
            "Started voice session %s (zone=%s, reason=%s, talk_stream=%s, half_duplex=%s, cached_greeting_bytes=%d)",
            session_id,
            zone.zone_id,
            trigger_reason,
            bridge.describe_streams().get("talk_stream", ""),
            zone.half_duplex_mode,
            len(self._cached_greeting_pcm24k),
        )

        if not self.settings.live_vision_greeting:
            session.prefill_task = asyncio.create_task(self._prefill_snapshot(session))
        session.loop_task = asyncio.create_task(self._capture_loop(session))
        self.event_bus.record_session_started(
            session_id=session_id,
            zone_id=zone.zone_id,
            trigger_reason=trigger_reason,
        )
        self.event_bus.emit(
            "session_started",
            session_id=session_id,
            zone_id=zone.zone_id,
            data={
                "trigger_reason": trigger_reason,
                "half_duplex_mode": zone.half_duplex_mode,
                "preempted": preempted,
            },
        )
        if zone.aec_stream_delay_ms > 0:
            session.session_notification_sent = True
            session.live_transcript_enabled = True
            self._spawn_bg_task(
                self.ha.dispatch_session_started(
                    session_id=session_id,
                    trigger_reason=trigger_reason,
                )
            )
            if not self.settings.live_vision_greeting:
                self._record_transcript_line(
                    session,
                    f"Agent: {self._cached_greeting_text or self.settings.resolved_greeting_text()}",
                    push=False,
                )
        return True, ("preempted_and_started" if preempted else "session_started")

    def _format_log_text(self, text: str) -> str:
        clean = text or ""
        if self.settings.log_conversation_text:
            return repr(clean)
        return f"<redacted chars={len(clean)} words={len(clean.split())}>"

    def _record_transcript_line(
        self,
        session: _ActiveDoorSession,
        line: str,
        *,
        push: bool = True,
    ) -> None:
        cleaned = " ".join(line.split())
        if not cleaned:
            return
        session.live_transcript_lines.append(cleaned)
        if push and session.live_transcript_enabled and self._active is session:
            self._spawn_bg_task(
                self.ha.dispatch_live_transcript_update(
                    session_id=session.session_id,
                    transcript_lines=list(session.live_transcript_lines),
                )
            )

    def _spawn_bg_task(self, coro: Coroutine[Any, Any, Any]) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _done(done_task: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(done_task)
            if not done_task.cancelled() and (exc := done_task.exception()) is not None:
                LOGGER.warning("Background notification task failed: %s", exc)

        task.add_done_callback(_done)

    def _dispatch_notification_once(
        self,
        session: _ActiveDoorSession,
        notification: OccupantNotification,
    ) -> None:
        if (
            session.context.notified_occupants
            or self._active is not session
            or not self._can_continue_session_for_zone(session.zone)
        ):
            return
        session.context.notified_occupants = True
        session.last_activity_at = time.monotonic()
        session.last_visitor_summary = notification.format_summary()
        if self.metrics is not None:
            self.metrics.notifications_sent_total += 1
        self.event_bus.record_session_notified(session_id=session.session_id)
        self.event_bus.emit(
            "tool_called",
            session_id=session.session_id,
            zone_id=session.zone.zone_id,
            data={
                "tool": "notify_occupants",
            },
        )
        notif_data: dict[str, Any] = {}
        if notification.visitor_name:
            notif_data["visitor_name"] = notification.visitor_name
        if notification.affiliation:
            notif_data["affiliation"] = notification.affiliation
        if notification.purpose:
            notif_data["purpose"] = notification.purpose
        self.event_bus.emit(
            "notification_dispatched",
            session_id=session.session_id,
            zone_id=session.zone.zone_id,
            data=notif_data,
        )
        LOGGER.info(
            "Dispatching household notification on %s (visitor=%s, purpose=%s, home_count=%d)",
            session.session_id,
            self._format_log_text(notification.visitor_name),
            self._format_log_text(notification.purpose),
            self.ha.occupants_home_count,
        )
        self._spawn_bg_task(
            self.ha.dispatch_visitor_summary(
                session_id=session.session_id,
                notification=notification,
                transcript_lines=(
                    list(session.live_transcript_lines)
                    if session.live_transcript_enabled
                    and (session.visitor_spoke or session.owner_took_over)
                    else None
                ),
            )
        )
        session_age = time.monotonic() - session.started_at
        if not session.context.standby_snapshot_refreshed and (
            not session.context.visual_summary.strip()
            or session_age >= self.settings.snapshot_refresh_min_age_seconds
        ):
            session.refresh_task = asyncio.create_task(self._refresh_standby_snapshot(session))

    async def _fetch_session_snapshot_for_zone(
        self, bridge: MediaTransport, zone: VoiceZoneConfig
    ) -> bytes | None:
        if self.settings.snapshot_prefer_ha_proxy and self._uses_default_camera(zone):
            snap = await self.ha.fetch_camera_snapshot()
            if snap is not None:
                return snap
            return await bridge.fetch_snapshot_jpeg()
        snap = await bridge.fetch_snapshot_jpeg()
        if snap is None and self._uses_default_camera(zone):
            snap = await self.ha.fetch_camera_snapshot()
        return snap

    async def _run_live_vision_greeting(
        self,
        session: _ActiveDoorSession,
        gen_id: int,
    ) -> None:
        """Fetch live porch snapshot, warm KV cache, and stream a visually grounded opening greeting."""
        t0 = time.perf_counter()
        _on_clause = self._make_clause_hold_callback(session)
        is_cancelled = self._make_is_cancelled(session, gen_id)
        try:
            person_detected = bool(
                self.trigger_filter.active_person_ids
            ) or session.context.trigger_reason.endswith("_qualified_person")
            if (
                session.context.trigger_reason == "physical_button_edge"
                and self.settings.snapshot_settle_delay_seconds > 0.0
            ):
                await asyncio.sleep(min(0.25, self.settings.snapshot_settle_delay_seconds))
            snap = await self._fetch_session_snapshot_for_zone(session.bridge, session.zone)
            if is_cancelled():
                return
            result = await self.loom.run_live_vision_greeting(
                ctx=session.context,
                snapshot_jpeg=snap,
                person_detected=person_detected,
                generation_id=gen_id,
                is_cancelled=is_cancelled,
                on_tts_pcm24k=lambda chunk, g: session.speaker_queue.enqueue_pcm24k(
                    chunk, generation_id=g
                ),
                on_tts_clause_start=_on_clause,
            )
            if result.barge_in_rolled_back and self._active is session:
                self.event_bus.record_barge_in(session_id=session.session_id)
                self.event_bus.emit(
                    "barge_in_rollback",
                    session_id=session.session_id,
                    turn_id=gen_id,
                    zone_id=session.zone.zone_id,
                    data={
                        "phase": "live_vision_greeting",
                        "had_spoken_note": bool(session.context.interrupted_assistant_note),
                    },
                )
            elif not result.cancelled and not is_cancelled():
                session.speaker_queue.flush_generation_tail(generation_id=gen_id)
                if result.assistant_reply:
                    self._record_transcript_line(session, f"Agent: {result.assistant_reply}")
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                self.event_bus.emit(
                    "live_vision_greeting_completed",
                    session_id=session.session_id,
                    turn_id=gen_id,
                    zone_id=session.zone.zone_id,
                    data={
                        "elapsed_ms": elapsed_ms,
                        "person_detected": person_detected,
                        "snap_bytes": len(snap) if snap else 0,
                        "ttft_ms": round(result.llm_ttft_seconds * 1000.0, 1),
                        "first_audio_ms": round(result.first_audio_seconds * 1000.0, 1),
                        "chars": len(result.assistant_reply or ""),
                    },
                )
                LOGGER.info(
                    "Live vision greeting gen=%d on %s in %.0fms (person_detected=%s, snap=%dB, ttft=%.0fms, first_audio=%.0fms): %s",
                    gen_id,
                    session.session_id,
                    elapsed_ms,
                    person_detected,
                    len(snap) if snap else 0,
                    result.llm_ttft_seconds * 1000.0,
                    result.first_audio_seconds * 1000.0,
                    self._format_log_text(result.assistant_reply),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Live vision greeting failed on %s", session.session_id)

    async def _stream_live_greeting(self, session: _ActiveDoorSession, gen_id: int) -> None:
        collected: list[bytes] = []

        def _collect_and_enqueue(chunk: bytes, g: int) -> None:
            collected.append(chunk)
            session.speaker_queue.enqueue_pcm24k(chunk, generation_id=g)

        try:
            ok = await self.loom.stream_tts_clause(
                self.settings.resolved_greeting_text(),
                generation_id=gen_id,
                is_cancelled=lambda: (
                    self._active is not session or session.barge_in.generation_id != gen_id
                ),
                on_tts_pcm24k=_collect_and_enqueue,
                instructions_override=(session.zone.tts_instructions or None),
                voice_override=(session.zone.tts_voice or None),
                atempo_override=session.zone.tts_atempo,
                supports_instructions_override=session.zone.tts_supports_instructions,
                tts_model_override=(session.zone.tts_model or None),
            )
            session.speaker_queue.flush_generation_tail(generation_id=gen_id)
            # Self-heal greeting cache from the first completed live greeting synthesis
            if (
                ok
                and collected
                and not self._cached_greeting_pcm24k
                and not session.zone.tts_model
                and not session.zone.tts_voice
            ):
                self._cached_greeting_pcm24k = b"".join(collected)
                LOGGER.info(
                    "Populated greeting cache from live fallback (%d bytes)",
                    len(self._cached_greeting_pcm24k),
                )
        except Exception:
            LOGGER.exception("Live greeting synthesis failed for %s", session.session_id)

    async def _prefill_snapshot(self, session: _ActiveDoorSession) -> None:
        t0 = time.perf_counter()
        try:
            if (
                session.context.trigger_reason == "physical_button_edge"
                and self.settings.snapshot_settle_delay_seconds > 0.0
            ):
                await asyncio.sleep(self.settings.snapshot_settle_delay_seconds)
            snap = await self._fetch_session_snapshot_for_zone(session.bridge, session.zone)
            await self.loom.prefill_session_context(ctx=session.context, snapshot_jpeg=snap)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.event_bus.emit(
                "prefill_completed",
                session_id=session.session_id,
                zone_id=session.zone.zone_id,
                data={
                    "elapsed_ms": elapsed_ms,
                    "snap_bytes": len(snap) if snap else 0,
                    "has_checkpoint": bool(session.context.loom_checkpoint),
                },
            )
            LOGGER.info(
                "Prefilled vision/KV context for %s in %.0fms (snap_bytes=%d, note=%s)",
                session.session_id,
                elapsed_ms,
                len(snap) if snap else 0,
                self._format_log_text(session.context.visual_summary),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.warning("Session prefill skipped on %s (%s)", session.session_id, exc)

    async def _refresh_standby_snapshot(self, session: _ActiveDoorSession) -> None:
        try:
            snap = await session.bridge.fetch_snapshot_jpeg()
            if snap is None and self._uses_default_camera(session.zone):
                snap = await self.ha.fetch_camera_snapshot()
            if snap and self._active is session:
                note = await self.loom.refresh_visual_summary(
                    ctx=session.context,
                    snapshot_jpeg=snap,
                )
                LOGGER.info(
                    "Refreshed post-notify standby snapshot on %s (note=%s)",
                    session.session_id,
                    self._format_log_text(note),
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.warning("Standby snapshot refresh skipped on %s (%s)", session.session_id, exc)

    def _is_speaker_queue_draining(self, session: _ActiveDoorSession) -> bool:
        reader_alive = session.speaker_queue.reader_active or session.bridge.talk_drain_connecting
        return (
            session.speaker_queue.queued_frames > 0
            and reader_alive
            and not session.bridge.talk_drain_failed
        )

    def _update_playback_state(self, session: _ActiveDoorSession) -> None:
        if not session.barge_in.speaking_active:
            session.playback_empty_since = None
            return
        turn_busy = session.turn_task is not None and not session.turn_task.done()
        if self._is_speaker_queue_draining(session) or turn_busy:
            session.playback_empty_since = None
            return
        now = time.monotonic()
        if session.playback_empty_since is None:
            session.playback_empty_since = now
        tail_s = (
            session.zone.post_playback_echo_tail_ms / 1000.0
            if (
                (session.zone.aec_stream_delay_ms > 0 or session.zone.half_duplex_mode)
                and session.barge_in.echo_window_active
            )
            else 0.0
        )
        elapsed = now - session.playback_empty_since
        if elapsed >= max(0.0, tail_s - 0.20):
            session.barge_in.decay_render_echo(0.80)
        if elapsed >= tail_s:
            session.barge_in.finish_assistant_playback()
            session.playback_empty_since = None

    def _should_close_empty_porch_button_session(
        self,
        session: _ActiveDoorSession,
        now: float,
    ) -> bool:
        if session.context.trigger_reason != "physical_button_edge":
            return False
        empty_since = self.trigger_filter.last_porch_empty_at
        if (
            empty_since is None
            or empty_since < session.started_at
            or self.trigger_filter.active_person_ids
        ):
            return False
        return (now - empty_since) >= self.settings.empty_porch_grace_seconds

    async def _capture_loop(self, session: _ActiveDoorSession) -> None:
        stop_reason = "capture_ended"
        try:
            session_timeout = (
                self.settings.max_session_seconds
                if self.settings.max_session_seconds > 0.0
                else None
            )
            mic_iter = (
                self._custom_mic_stream_factory()
                if self._custom_mic_stream_factory is not None
                else session.bridge.iter_mic_pcm16_16k()
            )
            async with asyncio.timeout(session_timeout):
                async for raw_pcm16_16k in mic_iter:
                    if self._active is not session or not self._can_continue_session_for_zone(
                        session.zone
                    ):
                        if self._is_door_open_for_zone(session.zone):
                            stop_reason = (
                                "front_door_opened"
                                if self._uses_default_door_sensor(session.zone)
                                else "zone_door_opened"
                            )
                        break
                    self._update_playback_state(session)
                    frame = await session.aec.process_capture(raw_pcm16_16k, sample_rate=16000)
                    if self.metrics is not None:
                        if frame.erle_db > 0:
                            self.metrics.last_aec_erle_db = frame.erle_db
                        self.metrics.last_aec_delay_ms = frame.delay_ms
                        self.metrics.last_aec_divergent_filter_fraction = (
                            frame.divergent_filter_fraction
                        )
                    event = session.barge_in.process_frame(frame)
                    if isinstance(event, CompletedVisitorTurn):
                        if session.eou_peek_task is not None and not session.eou_peek_task.done():
                            session.eou_peek_task.cancel()
                        session.last_activity_at = time.monotonic()
                        session.consecutive_silence_ticks = 0
                        session.cumulative_silence_seconds = 0.0
                        await self._start_turn_task(session, event)
                        continue
                    if (
                        self.settings.speculative_eou_enabled
                        and session.barge_in.utterance_open
                        and session.barge_in.utterance_speech_ms
                        >= self.settings.speculative_eou_min_speech_ms
                        and session.barge_in.trailing_silence_ms
                        >= self.settings.speculative_eou_pause_ms
                    ):
                        peek_key = (
                            session.barge_in.utterance_epoch,
                            session.barge_in.utterance_speech_ms,
                        )
                        if session.eou_last_peek_key[0] != peek_key[0]:
                            session.eou_peek_count = 0
                        if peek_key != session.eou_last_peek_key and session.eou_peek_count < 2:
                            snap_epoch, snap_pcm, snap_speech_ms, snap_silence_ms = (
                                session.barge_in.snapshot_utterance_pcm()
                            )
                            if (
                                session.eou_peek_task is not None
                                and not session.eou_peek_task.done()
                            ):
                                session.eou_peek_task.cancel()
                            session.eou_last_peek_key = peek_key
                            session.eou_peek_count += 1
                            session.eou_peek_task = asyncio.create_task(
                                self._run_speculative_eou_peek(
                                    session=session,
                                    snap_epoch=snap_epoch,
                                    snap_pcm=snap_pcm,
                                    snap_speech_ms=snap_speech_ms,
                                    snap_silence_ms=snap_silence_ms,
                                )
                            )
                    now = time.monotonic()
                    if self.trigger_filter.active_person_ids:
                        session.porch_empty_event_sent = False
                    turn_busy = session.turn_task is not None and not session.turn_task.done()
                    queue_draining = self._is_speaker_queue_draining(session)
                    if (
                        session.barge_in.speaking_active
                        or turn_busy
                        or queue_draining
                        or session.barge_in.utterance_open
                    ):
                        session.last_activity_at = now
                    elif self._should_hard_close_empty_porch_button_session(session, now):
                        LOGGER.info(
                            "Button session %s porch empty >= %.1fs failsafe; closing as person_departed",
                            session.session_id,
                            self.settings.empty_porch_hard_close_seconds,
                        )
                        stop_reason = "person_departed"
                        break
                    elif (
                        not session.porch_empty_event_sent
                        and self._should_close_empty_porch_button_session(session, now)
                    ):
                        session.porch_empty_event_sent = True
                        session.last_activity_at = now
                        porch_gen = session.barge_in.begin_assistant_turn(
                            echo_active=(
                                session.zone.aec_stream_delay_ms == 0
                                or session.barge_in.echo_window_active
                            )
                        )
                        session.playback_empty_since = None
                        session.turn_task = asyncio.create_task(
                            self._execute_agent_event(
                                session,
                                porch_gen,
                                event_text=(
                                    f"[Event: Porch camera no longer detects a person "
                                    f"({round(self.settings.empty_porch_grace_seconds)}s; "
                                    f"visitor_spoke={str(session.visitor_spoke).lower()}).]"
                                ),
                                end_reason="person_departed",
                            )
                        )
                    elif (
                        session.context.notified_occupants
                        and not session.context.standby_checkin_sent
                        and not session.owner_took_over
                        and self.settings.post_notify_checkin_seconds > 0.0
                        and self.settings.post_notify_checkin_seconds
                        < self.settings.post_notify_idle_timeout_seconds
                        and (now - session.last_activity_at)
                        >= self.settings.post_notify_checkin_seconds
                    ):
                        session.context.standby_checkin_sent = True
                        session.last_activity_at = now
                        checkin_gen = session.barge_in.begin_assistant_turn(
                            echo_active=(
                                session.zone.aec_stream_delay_ms == 0
                                or session.barge_in.echo_window_active
                            )
                        )
                        session.playback_empty_since = None
                        session.turn_task = asyncio.create_task(
                            self._execute_standby_checkin(session, checkin_gen)
                        )
                    elif session.context.notified_occupants and (
                        (now - session.last_activity_at)
                        >= self.settings.post_notify_idle_timeout_seconds
                        or (session.cumulative_silence_seconds + (now - session.last_activity_at))
                        >= self.settings.post_notify_idle_timeout_seconds
                    ):
                        LOGGER.info(
                            "Post-notification standby idle timeout (%.1fs) reached on %s",
                            self.settings.post_notify_idle_timeout_seconds,
                            session.session_id,
                        )
                        stop_reason = "post_notify_idle"
                        break
                    elif (
                        self.settings.silence_tick_seconds > 0.0
                        and (now - session.last_activity_at) >= self.settings.silence_tick_seconds
                    ):
                        elapsed_s = now - session.last_activity_at
                        session.consecutive_silence_ticks += 1
                        session.cumulative_silence_seconds += elapsed_s
                        session.last_activity_at = now
                        if (
                            self.settings.max_consecutive_silence_ticks > 0
                            and session.consecutive_silence_ticks
                            > self.settings.max_consecutive_silence_ticks
                        ):
                            LOGGER.info(
                                "Silence circuit breaker (%d ticks) reached on %s",
                                self.settings.max_consecutive_silence_ticks,
                                session.session_id,
                            )
                            stop_reason = "silence_circuit_breaker"
                            break
                        tick_gen = session.barge_in.begin_assistant_turn(
                            echo_active=(
                                session.zone.aec_stream_delay_ms == 0
                                or session.barge_in.echo_window_active
                            )
                        )
                        session.playback_empty_since = None
                        event_text = (
                            f"[Event: Visitor silent for {round(session.cumulative_silence_seconds)}s "
                            f"(consecutive tick {session.consecutive_silence_ticks}; "
                            f"household_notified={str(session.context.notified_occupants).lower()}; "
                            f"standby_checkin_sent={str(session.context.standby_checkin_sent).lower()}; "
                            f"owner_took_over={str(session.owner_took_over).lower()}).]"
                        )
                        session.turn_task = asyncio.create_task(
                            self._execute_agent_event(
                                session,
                                tick_gen,
                                event_text=event_text,
                                end_reason="concierge_concluded",
                            )
                        )
        except TimeoutError:
            stop_reason = "max_duration"
            LOGGER.info("Doorbell session %s reached max duration", session.session_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Doorbell session %s capture loop failed", session.session_id)
        finally:
            if self._active is session:
                if stop_reason == "front_door_opened" or session.door_winddown_task is not None:
                    if session.door_winddown_task is None:
                        await self.handle_door_opened()
                else:
                    if stop_reason in {
                        "max_duration",
                        "post_notify_idle",
                    } and self._can_continue_session_for_zone(session.zone):
                        await self._speak_closing_goodbye(session, reason=stop_reason)
                    if self._active is session:
                        await self.stop_active_session(reason=stop_reason)

    async def _speak_closing_goodbye(
        self,
        session: _ActiveDoorSession,
        *,
        reason: str,
        allow_when_door_open: bool = False,
        timeout_seconds: float = 8.5,
        first_audio_timeout_seconds: float | None = None,
    ) -> None:
        if (
            self._active is not session
            or not self.ha.ai_enabled
            or (self._is_door_open_for_zone(session.zone) and not allow_when_door_open)
            or session.bridge.talk_drain_failed
        ):
            return
        if session.turn_task is not None and not session.turn_task.done():
            session.turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await session.turn_task
        gen = session.barge_in.begin_assistant_turn(
            echo_active=(
                session.zone.aec_stream_delay_ms == 0 or session.barge_in.echo_window_active
            )
        )
        session.speaker_queue.flush_stale(min_generation_id=gen)
        session.playback_empty_since = None
        effective_scale = self._effective_tts_cushion_scale()

        def _on_clause(clause_text: str, gen_id: int) -> None:
            if session.zone.aec_stream_delay_ms <= 0:
                return
            buf_frames, hold_s = compute_adaptive_tts_hold(clause_text, scale=effective_scale)
            session.speaker_queue.set_generation_hold_hint(
                generation_id=gen_id,
                buffer_frames=buf_frames,
                hold_seconds=hold_s,
            )

        first_audio_evt = asyncio.Event()

        def _on_pcm(chunk: bytes, g: int) -> None:
            if chunk:
                first_audio_evt.set()
            session.speaker_queue.enqueue_pcm24k(chunk, generation_id=g)

        try:
            async with asyncio.timeout(timeout_seconds):
                await session.bridge.ensure_talk_drain(
                    session.session_id,
                    epoch=session.speaker_queue.stream_epoch,
                    on_talk_ready=session.speaker_queue.mark_talk_ready,
                    speaker_queue=session.speaker_queue,
                )
                goodbye_coro = self.loom.run_closing_goodbye(
                    ctx=session.context,
                    reason=reason,
                    generation_id=gen,
                    is_cancelled=lambda: (
                        self._active is not session
                        or not self.ha.ai_enabled
                        or (self._is_door_open_for_zone(session.zone) and not allow_when_door_open)
                        or session.barge_in.generation_id != gen
                    ),
                    on_tts_pcm24k=_on_pcm,
                    on_tts_clause_start=_on_clause,
                )
                if first_audio_timeout_seconds is not None:
                    goodbye_task = asyncio.create_task(goodbye_coro)
                    wait_audio = asyncio.create_task(first_audio_evt.wait())
                    try:
                        done, _ = await asyncio.wait(
                            {goodbye_task, wait_audio},
                            timeout=first_audio_timeout_seconds,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not done:
                            goodbye_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await goodbye_task
                            LOGGER.warning(
                                "Closing goodbye first-audio timed out after %.2fs on %s (%s)",
                                first_audio_timeout_seconds,
                                session.session_id,
                                reason,
                            )
                            return
                        result = await goodbye_task
                    finally:
                        if not wait_audio.done():
                            wait_audio.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await wait_audio
                else:
                    result = await goodbye_coro
                if (
                    not result.cancelled
                    and result.assistant_reply
                    and self._active is session
                    and session.barge_in.generation_id == gen
                ):
                    session.speaker_queue.flush_generation_tail(generation_id=gen)
                    self._record_transcript_line(session, f"Agent: {result.assistant_reply}")
                    LOGGER.info(
                        "Spoke closing goodbye gen=%d on %s (%s): %s",
                        gen,
                        session.session_id,
                        reason,
                        self._format_log_text(result.assistant_reply),
                    )
                    await self._drain_closing_utterance(session, gen)
        except TimeoutError:
            LOGGER.warning(
                "Closing goodbye timed out on %s (%s)",
                session.session_id,
                reason,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.warning("Closing goodbye skipped on %s (%s)", session.session_id, exc)

    def _should_hard_close_empty_porch_button_session(
        self, session: _ActiveDoorSession, now: float
    ) -> bool:
        if session.context.trigger_reason != "physical_button_edge":
            return False
        empty_since = self.trigger_filter.last_porch_empty_at
        if (
            empty_since is None
            or empty_since < session.started_at
            or self.trigger_filter.active_person_ids
        ):
            return False
        threshold = max(
            self.settings.empty_porch_grace_seconds,
            self.settings.empty_porch_hard_close_seconds,
        )
        return (now - empty_since) >= threshold

    async def _execute_agent_event(
        self,
        session: _ActiveDoorSession,
        generation_id: int,
        *,
        event_text: str,
        force_end_after_speech: bool = False,
        fallback_utterance: str = "",
        end_reason: str = "concierge_concluded",
    ) -> None:
        _on_clause = self._make_clause_hold_callback(session)
        is_cancelled = self._make_is_cancelled(session, generation_id)

        try:
            await session.bridge.ensure_talk_drain(
                session.session_id,
                epoch=session.speaker_queue.stream_epoch,
                on_talk_ready=session.speaker_queue.mark_talk_ready,
                speaker_queue=session.speaker_queue,
            )
            session.context.occupants_home_count = self.ha.occupants_home_count
            session.context.door_state = (
                "open" if self._is_door_open_for_zone(session.zone) else "closed"
            )
            result = await self.loom.run_agent_event(
                ctx=session.context,
                event_text=event_text,
                generation_id=generation_id,
                is_cancelled=is_cancelled,
                on_tts_pcm24k=lambda chunk, g: session.speaker_queue.enqueue_pcm24k(
                    chunk, generation_id=g
                ),
                on_tts_clause_start=_on_clause,
                on_notification=lambda notif: self._dispatch_notification_once(session, notif),
            )
            if (
                not result.cancelled
                and not result.assistant_reply
                and fallback_utterance
                and not is_cancelled()
            ):
                _on_clause(fallback_utterance, generation_id)
                ok = await self.loom.stream_tts_clause(
                    fallback_utterance,
                    generation_id=generation_id,
                    is_cancelled=is_cancelled,
                    on_tts_pcm24k=lambda chunk, g: session.speaker_queue.enqueue_pcm24k(
                        chunk, generation_id=g
                    ),
                    instructions_override=(session.zone.tts_instructions or None),
                    voice_override=(session.zone.tts_voice or None),
                    atempo_override=session.zone.tts_atempo,
                    supports_instructions_override=session.zone.tts_supports_instructions,
                    tts_model_override=(session.zone.tts_model or None),
                )
                if ok:
                    if (
                        not session.context.messages
                        or session.context.messages[-1].get("role") != "user"
                    ):
                        session.context.messages.append(
                            {"role": "user", "content": "[Household response selected]"}
                        )
                    session.context.messages.append(
                        {"role": "assistant", "content": fallback_utterance}
                    )
                    result = type(result)(
                        visitor_transcript="",
                        assistant_reply=fallback_utterance,
                        notification=result.notification,
                        end_session_requested=result.end_session_requested,
                        stay_silent_requested=False,
                        cancelled=False,
                        llm_ttft_seconds=result.llm_ttft_seconds,
                        first_audio_seconds=result.first_audio_seconds,
                        kv_attached_tokens=result.kv_attached_tokens,
                    )
            if not result.cancelled and result.assistant_reply:
                session.speaker_queue.flush_generation_tail(generation_id=generation_id)
                session.last_activity_at = time.monotonic()
                self._record_transcript_line(session, f"Agent: {result.assistant_reply}")
            if result.notification is not None:
                self._dispatch_notification_once(session, result.notification)
            LOGGER.info(
                "Agent event gen=%d on %s | silent=%s end=%s cancelled=%s kv_pos=%s | ttft=%.0fms first_audio=%.0fms | event=%s -> reply=%s",
                generation_id,
                session.session_id,
                result.stay_silent_requested,
                result.end_session_requested or force_end_after_speech,
                result.cancelled,
                result.kv_attached_tokens,
                result.llm_ttft_seconds * 1000.0,
                result.first_audio_seconds * 1000.0,
                self._format_log_text(event_text),
                self._format_log_text(result.assistant_reply),
            )
            if (
                (result.end_session_requested or force_end_after_speech)
                and not result.cancelled
                and self._active is session
                and session.barge_in.generation_id == generation_id
            ):
                if result.assistant_reply:
                    await self._drain_closing_utterance(session, generation_id)
                if self._active is session and session.barge_in.generation_id == generation_id:
                    await self.stop_active_session(reason=end_reason)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception(
                "Agent event failed in session %s (%r)", session.session_id, event_text
            )
            if (
                fallback_utterance
                and self._active is session
                and self._can_continue_session_for_zone(session.zone)
                and session.barge_in.generation_id == generation_id
            ):
                self._record_transcript_line(session, f"Agent: {fallback_utterance}")
                await self._speak_owner_utterance(
                    session,
                    fallback_utterance,
                    generation_id,
                    end_after_speech=force_end_after_speech,
                )
        finally:
            self._finish_playback_if_idle(session, generation_id)

    def _make_is_cancelled(
        self,
        session: _ActiveDoorSession,
        generation_id: int,
    ) -> Callable[[], bool]:
        return lambda: (
            self._active is not session
            or not self._can_continue_session_for_zone(session.zone)
            or session.barge_in.generation_id != generation_id
        )

    def _make_clause_hold_callback(
        self,
        session: _ActiveDoorSession,
    ) -> Callable[[str, int], None]:
        effective_scale = self._effective_tts_cushion_scale()

        def _on_clause(clause_text: str, gen_id: int) -> None:
            if session.zone.aec_stream_delay_ms <= 0:
                return
            buf_frames, hold_s = compute_adaptive_tts_hold(clause_text, scale=effective_scale)
            session.speaker_queue.set_generation_hold_hint(
                generation_id=gen_id,
                buffer_frames=buf_frames,
                hold_seconds=hold_s,
            )

        return _on_clause

    def _finish_playback_if_idle(
        self,
        session: _ActiveDoorSession,
        generation_id: int,
    ) -> None:
        if (
            session.barge_in.generation_id == generation_id
            and not self._is_speaker_queue_draining(session)
            and (
                (session.zone.aec_stream_delay_ms == 0 and not session.zone.half_duplex_mode)
                or not session.barge_in.echo_window_active
            )
        ):
            session.barge_in.finish_assistant_playback()

    async def _execute_standby_checkin(
        self,
        session: _ActiveDoorSession,
        generation_id: int,
    ) -> None:
        try:
            await session.bridge.ensure_talk_drain(
                session.session_id,
                epoch=session.speaker_queue.stream_epoch,
                on_talk_ready=session.speaker_queue.mark_talk_ready,
                speaker_queue=session.speaker_queue,
            )
            result = await self.loom.run_standby_smalltalk_checkin(
                ctx=session.context,
                generation_id=generation_id,
                is_cancelled=self._make_is_cancelled(session, generation_id),
                on_tts_pcm24k=lambda chunk, g: session.speaker_queue.enqueue_pcm24k(
                    chunk, generation_id=g
                ),
                on_tts_clause_start=self._make_clause_hold_callback(session),
            )
            if not result.cancelled:
                session.speaker_queue.flush_generation_tail(generation_id=generation_id)
                session.last_activity_at = time.monotonic()
            if result.assistant_reply:
                self._record_transcript_line(session, f"Agent: {result.assistant_reply}")
            LOGGER.info(
                "Standby check-in gen=%d on %s | cancelled=%s kv_pos=%s | ttft=%.0fms first_audio=%.0fms | reply=%s",
                generation_id,
                session.session_id,
                result.cancelled,
                result.kv_attached_tokens,
                result.llm_ttft_seconds * 1000.0,
                result.first_audio_seconds * 1000.0,
                self._format_log_text(result.assistant_reply),
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Standby small-talk check-in failed in session %s", session.session_id)
        finally:
            self._finish_playback_if_idle(session, generation_id)

    async def _run_speculative_eou_peek(
        self,
        *,
        session: _ActiveDoorSession,
        snap_epoch: int,
        snap_pcm: bytes,
        snap_speech_ms: int,
        snap_silence_ms: int,
    ) -> None:
        try:
            transcript, stt_sec = await self.loom.transcribe_pcm16_16k(snap_pcm)
            if self._active is not session or not self._can_continue_session_for_zone(session.zone):
                return
            decision = self._eou_policy.evaluate(
                RecognitionObservation(
                    text=transcript,
                    is_final=False,
                    speech_ms=snap_speech_ms,
                    trailing_silence_ms=snap_silence_ms,
                    latency_seconds=stt_sec,
                    revision=1,
                ),
                threshold=self.settings.speculative_eou_threshold,
            )
            committed_early = False
            if decision.commit_early:
                early_turn = session.barge_in.commit_utterance_early(
                    expected_epoch=snap_epoch,
                    expected_speech_ms=snap_speech_ms,
                )
                if early_turn is not None:
                    committed_early = True
                    session.last_activity_at = time.monotonic()
                    session.consecutive_silence_ticks = 0
                    session.cumulative_silence_seconds = 0.0
                    await self._start_turn_task(
                        session,
                        early_turn,
                        precomputed_transcript=(transcript, stt_sec),
                    )
            self.event_bus.emit(
                "eou_peek",
                session_id=session.session_id,
                zone_id=session.zone.zone_id,
                data={
                    "committed_early": committed_early,
                    "score": round(decision.score, 3),
                    "reason": decision.reason,
                    "speech_ms": snap_speech_ms,
                    "trailing_silence_ms": snap_silence_ms,
                    "stt_ms": round(stt_sec * 1000.0, 1),
                    "chars": len(transcript),
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.debug("Speculative EOU peek skipped on %s (%s)", session.session_id, exc)

    async def _start_turn_task(
        self,
        session: _ActiveDoorSession,
        turn: CompletedVisitorTurn,
        *,
        precomputed_transcript: tuple[str, float] | None = None,
    ) -> None:
        async with session.turn_start_lock:
            if self._active is not session or not self._can_continue_session_for_zone(session.zone):
                return
            if session.turn_task is not None and not session.turn_task.done():
                session.turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await session.turn_task
            if self._active is not session or not self._can_continue_session_for_zone(session.zone):
                return
            if session.prefill_task is not None and not session.prefill_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(session.prefill_task), timeout=0.15)
                except TimeoutError:
                    session.prefill_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await session.prefill_task
            if self._active is not session or not self._can_continue_session_for_zone(session.zone):
                return

            reply_gen = session.barge_in.begin_assistant_turn(
                echo_active=(
                    session.zone.aec_stream_delay_ms == 0 or session.barge_in.echo_window_active
                )
            )
            session.playback_empty_since = None
            session.turn_task = asyncio.create_task(
                self._execute_turn(
                    session,
                    turn.pcm16_16k,
                    reply_gen,
                    precomputed_transcript=precomputed_transcript,
                    barge_in=turn.barge_in,
                )
            )

    async def _execute_turn(
        self,
        session: _ActiveDoorSession,
        pcm16_16k: bytes,
        generation_id: int,
        override_text: str | None = None,
        *,
        override_stt_latency_seconds: float = 0.0,
        precomputed_transcript: tuple[str, float] | None = None,
        barge_in: bool = False,
    ) -> None:
        try:
            await session.bridge.ensure_talk_drain(
                session.session_id,
                epoch=session.speaker_queue.stream_epoch,
                on_talk_ready=session.speaker_queue.mark_talk_ready,
                speaker_queue=session.speaker_queue,
            )
            session.context.occupants_home_count = self.ha.occupants_home_count
            session.context.door_state = (
                "open" if self._is_door_open_for_zone(session.zone) else "closed"
            )

            def _on_visitor_transcript(text: str) -> None:
                if text.strip():
                    session.visitor_spoke = True
                self._record_transcript_line(session, f"Visitor: {text}")

            result = await self.loom.run_visitor_turn(
                ctx=session.context,
                pcm16_16k=pcm16_16k,
                generation_id=generation_id,
                is_cancelled=self._make_is_cancelled(session, generation_id),
                on_tts_pcm24k=lambda chunk, g: session.speaker_queue.enqueue_pcm24k(
                    chunk, generation_id=g
                ),
                on_tts_clause_start=self._make_clause_hold_callback(session),
                on_visitor_transcript=_on_visitor_transcript,
                on_notification=lambda notif: self._dispatch_notification_once(session, notif),
                override_visitor_text=override_text,
                override_stt_latency_seconds=override_stt_latency_seconds,
                precomputed_transcript=precomputed_transcript,
                barge_in=barge_in,
            )
            if not result.cancelled:
                session.speaker_queue.flush_generation_tail(generation_id=generation_id)
                self.event_bus.record_turn_completed(
                    session_id=session.session_id,
                    first_audio_seconds=result.first_audio_seconds,
                )
                self.event_bus.emit(
                    "turn_completed",
                    session_id=session.session_id,
                    turn_id=generation_id,
                    zone_id=session.zone.zone_id,
                    data={
                        "stt_ms": round(result.stt_latency_seconds * 1000.0, 1),
                        "ttft_ms": round(result.llm_ttft_seconds * 1000.0, 1),
                        "first_audio_ms": round(result.first_audio_seconds * 1000.0, 1),
                        "end_session": result.end_session_requested,
                        "notified": session.context.notified_occupants,
                        "kv_pos": result.kv_attached_tokens,
                        "speculative_eou": precomputed_transcript is not None,
                    },
                )
                if result.end_session_requested:
                    self.event_bus.emit(
                        "tool_called",
                        session_id=session.session_id,
                        turn_id=generation_id,
                        zone_id=session.zone.zone_id,
                        data={"tool": "end_session"},
                    )
            elif result.barge_in_rolled_back and self._active is session:
                self.event_bus.record_barge_in(session_id=session.session_id)
                self.event_bus.emit(
                    "barge_in_rollback",
                    session_id=session.session_id,
                    turn_id=generation_id,
                    zone_id=session.zone.zone_id,
                    data={
                        "had_spoken_note": bool(session.context.interrupted_assistant_note),
                        "had_user_note": bool(session.context.interrupted_user_text),
                    },
                )
            if result.assistant_reply:
                self._record_transcript_line(session, f"Agent: {result.assistant_reply}")
            LOGGER.info(
                "Turn gen=%d on %s | cancelled=%s kv_pos=%s notified=%s end=%s | stt=%.0fms ttft=%.0fms first_audio=%.0fms | visitor=%s -> reply=%s",
                generation_id,
                session.session_id,
                result.cancelled,
                result.kv_attached_tokens,
                session.context.notified_occupants,
                result.end_session_requested,
                result.stt_latency_seconds * 1000.0,
                result.llm_ttft_seconds * 1000.0,
                result.first_audio_seconds * 1000.0,
                self._format_log_text(result.visitor_transcript),
                self._format_log_text(result.assistant_reply),
            )
            if result.notification is not None:
                self._dispatch_notification_once(session, result.notification)
            if result.end_session_requested and not result.cancelled and self._active is session:
                await self._drain_closing_utterance(session, generation_id)
                if self._active is session and session.barge_in.generation_id == generation_id:
                    await self.stop_active_session(reason="concierge_concluded")
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Doorbell turn failed in session %s", session.session_id)
        finally:
            self._finish_playback_if_idle(session, generation_id)

    async def _drain_closing_utterance(
        self,
        session: _ActiveDoorSession,
        generation_id: int,
    ) -> None:
        deadline = time.monotonic() + 8.0
        while (  # noqa: ASYNC110
            self._active is session
            and session.barge_in.generation_id == generation_id
            and self._can_continue_session_for_zone(session.zone)
            and self._is_speaker_queue_draining(session)
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.025)
        if (
            session.zone.aec_stream_delay_ms > 0 or session.zone.half_duplex_mode
        ) and session.barge_in.echo_window_active:
            settle_until = min(
                deadline,
                time.monotonic() + min(0.95, session.zone.post_playback_echo_tail_ms / 1000.0),
            )
            while (  # noqa: ASYNC110
                self._active is session
                and session.barge_in.generation_id == generation_id
                and self._can_continue_session_for_zone(session.zone)
                and time.monotonic() < settle_until
            ):
                await asyncio.sleep(0.025)

    async def stop_active_session(
        self,
        *,
        reason: str,
        expected_session_id: str | None = None,
    ) -> None:
        session = self._active
        if expected_session_id is not None and (
            session is None or session.session_id != expected_session_id
        ):
            if (
                session is None
                and self._teardown_session_id == expected_session_id
                and self._teardown_future is not None
                and not self._teardown_future.done()
            ):
                await asyncio.shield(self._teardown_future)
            return
        if session is None:
            if self._teardown_future is not None and not self._teardown_future.done():
                await asyncio.shield(self._teardown_future)
            return
        loop = asyncio.get_running_loop()
        teardown_fut: asyncio.Future[None] = loop.create_future()
        self._teardown_future = teardown_fut
        self._teardown_session_id = session.session_id
        self._active = None
        try:
            LOGGER.info("Stopping doorbell session %s (%s)", session.session_id, reason)
            self.event_bus.record_session_ended(session_id=session.session_id, reason=reason)
            self.event_bus.emit(
                "session_ended",
                session_id=session.session_id,
                zone_id=session.zone.zone_id,
                data={
                    "reason": reason,
                    "visitor_spoke": session.visitor_spoke,
                    "notified": session.context.notified_occupants,
                },
            )
            if self.metrics is not None:
                self.metrics.active_sessions = 0

            session.barge_in.cancel_active_generation()
            session.speaker_queue.close()
            self.trigger_filter.note_session_ended()
            if reason != "ai_disabled":
                has_dialogue = session.visitor_spoke or session.owner_took_over
                if has_dialogue and (
                    session.live_transcript_lines
                    or (
                        session.session_notification_sent and not session.context.notified_occupants
                    )
                ):
                    self._spawn_bg_task(
                        self.ha.dispatch_live_transcript_update(
                            session_id=session.session_id,
                            transcript_lines=list(session.live_transcript_lines),
                            session_ended=True,
                        )
                    )
                elif session.context.notified_occupants and session.session_notification_sent:
                    self._spawn_bg_task(
                        self.ha.dispatch_live_transcript_update(
                            session_id=session.session_id,
                            transcript_lines=[],
                            session_ended=True,
                            ended_summary=session.last_visitor_summary,
                        )
                    )
                elif session.session_notification_sent:
                    self._spawn_bg_task(
                        self.ha.dispatch_clear_session_notification(
                            session_id=session.session_id,
                        )
                    )

            current = asyncio.current_task()
            bg_to_cancel = list(self._bg_tasks) if reason == "ai_disabled" else []
            to_cancel = [
                task
                for task in (
                    session.turn_task,
                    session.eou_peek_task,
                    session.prefill_task,
                    session.refresh_task,
                    session.loop_task,
                    (
                        session.door_winddown_task
                        if reason in {"preempted_by_higher_priority_zone", "app_shutdown"}
                        else None
                    ),
                    *bg_to_cancel,
                )
                if task is not None and task is not current and not task.done()
            ]
            for task in to_cancel:
                task.cancel()

            async def _await_cancelled_tasks() -> None:
                if to_cancel:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(
                            asyncio.gather(*to_cancel, return_exceptions=True),
                            timeout=0.8,
                        )

            await asyncio.gather(
                _await_cancelled_tasks(),
                session.bridge.stop_talk_drain(),
                self._release_aec(session.aec),
                return_exceptions=True,
            )
        finally:
            if not teardown_fut.done():
                teardown_fut.set_result(None)
            self._teardown_session_id = None
            if not self._duplex_swapping and self._current_active() is None:
                self._duplex_idle_event.set()
            if (
                reason not in {"app_shutdown", "ai_disabled", "preempted_by_higher_priority_zone"}
                and not self.settings.passive_mode
                and not self.settings.live_vision_greeting
                and not self.settings.greeting_text.strip()
            ):
                self._spawn_bg_task(
                    self.warm_greeting_cache(
                        max_attempts=1,
                        initial_backoff_seconds=0.0,
                        force=True,
                    )
                )
