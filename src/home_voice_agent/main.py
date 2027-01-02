from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import re
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator, model_validator

from . import __version__
from .aec import AecUnavailableError, WarmAecWorkerPool, probe_aec_worker
from .ha_ws import HomeAssistantBridge
from .loom_engine import (
    MAX_TTS_CHARS,
    LoomConversationEngine,
    OpenAICompatEngine,
    _normalize_openai_base_url,
)
from .loom_lock import LoomProvenanceError, load_loom_lock, verify_live_loom_models
from .loom_text import MAX_TONE_INSTRUCTION_CHARS
from .media_transports import build_zone_transport
from .metrics import AgentMetrics
from .mqtt_events import MqttEventPublisher
from .observability import EventBus, _scrub_string
from .omni_engine import LoomOmniEngine
from .orchestrator import DoorbellOrchestrator
from .ports import CONTEXT_KEY_PATTERN, HomePlatform, MediaTransport, VoiceEngine
from .realtime_engine import LoomRealtimeDuplexEngine
from .rocm_engine import RocmConversationEngine
from .rocm_lock import RocmProvenanceError, load_rocm_lock, verify_live_rocm_models
from .settings import Settings
from .stacks import ResolvedStackSummary, infer_effective_stack_id, resolve_stack_summary
from .standalone_platform import StandalonePlatform
from .triggers import FrigateMqttListener, OnvifButtonListener
from .zones import DEFAULT_ZONE_ID, load_zones_config

LOGGER = logging.getLogger(__name__)

_SHORT_ACTION_TO_VERB: dict[str, str] = {
    "WAIT": "DOORBELL_AI_WAIT",
    "ASK_REASON": "DOORBELL_AI_ASK_REASON",
    "LEAVE": "DOORBELL_AI_LEAVE",
    "REPLY": "DOORBELL_AI_REPLY",
    "STOP": "DOORBELL_AI_STOP",
}


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})
_EVENT_BEARER_SCHEME = HTTPBearer(auto_error=False)
_READY_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"<>]+")


def _sanitize_readyz_error(exc: Exception) -> str:
    """Return a concise, credential- and URL-free error string for unauthenticated /readyz."""
    raw = _scrub_string(str(exc))
    redacted = _READY_URL_RE.sub("[REDACTED_URL]", raw)
    redacted = " ".join(redacted.split())[:160]
    if redacted:
        return f"{type(exc).__name__}: {redacted}"
    return type(exc).__name__


def _extract_coupled_audio(payload: Any, model_id: str) -> dict[str, Any] | None:
    """Extract sanitized coupled_audio capability metadata from /v1/status or /v1/models."""
    if not isinstance(payload, dict):
        return None
    raw_ca: Any = None
    saw_model_list = False
    for list_key in ("models", "data"):
        items = payload.get(list_key)
        if not isinstance(items, list):
            continue
        saw_model_list = True
        matched: dict[str, Any] | None = None
        for entry in items:
            if not isinstance(entry, dict):
                continue
            loom_meta = entry.get("loom")
            if isinstance(loom_meta, dict) and isinstance(loom_meta.get("coupled_audio"), dict):
                entry_id = str(entry.get("id") or "")
                if entry_id == model_id:
                    matched = loom_meta["coupled_audio"]
                    break
                if not entry_id and matched is None:
                    matched = loom_meta["coupled_audio"]
        if matched is not None:
            raw_ca = matched
            break
    if raw_ca is None and not saw_model_list:
        loom_meta = payload.get("loom")
        if isinstance(loom_meta, dict) and isinstance(loom_meta.get("coupled_audio"), dict):
            raw_ca = loom_meta["coupled_audio"]
        elif isinstance(payload.get("coupled_audio"), dict):
            raw_ca = payload["coupled_audio"]
    if not isinstance(raw_ca, dict):
        return None
    ready_flag = bool(raw_ca.get("ready", False))
    tap_ready = bool(raw_ca.get("tap_ready", ready_flag))
    speech_ready = bool(raw_ca.get("speech_ready", ready_flag))
    out: dict[str, Any] = {
        "speech_ready": speech_ready,
        "tap_ready": tap_ready,
        "ready": ready_flag if "ready" in raw_ca else tap_ready,
    }
    raw_voices = raw_ca.get("voices")
    if isinstance(raw_voices, list):
        voices: list[str] = []
        for item in raw_voices:
            if isinstance(item, str) and item.strip():
                voices.append(item.strip())
            elif isinstance(item, dict):
                name = item.get("name") or item.get("canonical_name")
                if isinstance(name, str) and name.strip():
                    voices.append(name.strip())
        if voices:
            out["voices"] = voices
    return out


def _sanitize_backend_readiness(verified: dict[str, Any]) -> dict[str, Any]:
    """Strip configured endpoint URLs/credentials before returning readiness publicly."""
    out: dict[str, Any] = {
        "ok": bool(verified.get("ok", True)),
        "engine": str(verified.get("engine") or ""),
    }
    if isinstance(verified.get("verified_slots"), list):
        out["verified_slots"] = list(verified["verified_slots"])
    if isinstance(verified.get("models"), dict):
        out["models"] = {str(k): str(v) for k, v in verified["models"].items()}
    if isinstance(verified.get("tap_mode"), str) and verified["tap_mode"]:
        out["tap_mode"] = verified["tap_mode"]
    if isinstance(verified.get("fallback_speech_ready"), bool):
        out["fallback_speech_ready"] = verified["fallback_speech_ready"]
    coupled_audio = verified.get("coupled_audio")
    if isinstance(coupled_audio, dict):
        safe_ca: dict[str, Any] = {
            "speech_ready": bool(coupled_audio.get("speech_ready", False)),
            "tap_ready": bool(coupled_audio.get("tap_ready", False)),
            "ready": bool(coupled_audio.get("ready", False)),
        }
        if isinstance(coupled_audio.get("source"), str) and coupled_audio["source"]:
            safe_ca["source"] = coupled_audio["source"]
        if isinstance(coupled_audio.get("voices"), list):
            safe_ca["voices"] = [
                _scrub_string(v) for v in coupled_audio["voices"] if isinstance(v, str) and v
            ]
        out["coupled_audio"] = safe_ca
    details = verified.get("details")
    if isinstance(details, dict):
        safe_details: dict[str, dict[str, str]] = {}
        for slot_name, slot_info in details.items():
            if not isinstance(slot_info, dict):
                continue
            entry: dict[str, str] = {}
            for field_name in ("model_id", "loom_kind", "registration", "kind"):
                val = slot_info.get(field_name)
                if isinstance(val, str) and val:
                    entry[field_name] = val
            safe_details[str(slot_name)] = entry
        out["details"] = safe_details
    return out


class HealthzResponse(BaseModel):
    """Liveness probe response."""

    ok: bool
    service: str
    version: str
    passive_mode: bool
    stack_profile: str
    inference_backend: str
    home_platform: str
    media_transport: str


class RingEventRequest(BaseModel):
    """Trigger a doorbell button-press session (from any NVR, camera, or webhook)."""

    event_id: str | None = Field(
        default=None,
        description="Optional idempotency key; auto-generated when omitted.",
    )
    source: str = Field(
        default="webhook",
        min_length=1,
        description="Origin label for logs (e.g. 'unifi', 'scrypted', 'homekit', 'webhook').",
    )
    context: str = Field(
        default="",
        max_length=300,
        description="Optional trusted context note appended to this session's environment context.",
    )
    zone_id: str | None = Field(
        default=None,
        description="Optional target zone ID (defaults to primary zone).",
    )

    @field_validator("source")
    @classmethod
    def _strip_source(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("source must not be empty")
        return clean


class PersonEventRequest(BaseModel):
    """Report a person arrival or departure from any camera/NVR webhook."""

    state: Literal["detected", "departed"] = Field(
        description="Whether a person was detected on the porch or departed."
    )
    event_id: str = Field(min_length=1, description="Tracker/event ID from the camera or NVR.")
    area: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional bounding-box pixel area (defaults to configured minimum threshold).",
    )
    dwell_seconds: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional dwell time in seconds (defaults to configured minimum threshold).",
    )
    source: str = Field(default="webhook", min_length=1, description="Camera/NVR source label.")
    context: str = Field(
        default="",
        max_length=300,
        description="Optional trusted context note appended to this session's environment context.",
    )
    zone_id: str | None = Field(
        default=None,
        description="Optional target zone ID (defaults to primary zone).",
    )

    @field_validator("source")
    @classmethod
    def _strip_source(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("source must not be empty")
        return clean


class DoorEventRequest(BaseModel):
    """Update physical door contact state (stops active session when opened)."""

    open: bool = Field(description="True when the physical door is open, False when closed.")
    zone_id: str | None = Field(
        default=None,
        description="Optional target zone ID (defaults to primary zone).",
    )


class AnnounceEventRequest(BaseModel):
    """Play a serialized one-way spoken announcement over a zone speaker (zero mic/AEC/VAD)."""

    zone_id: str | None = Field(
        default=None,
        description="Optional target zone ID (defaults to primary zone).",
    )
    mode: Literal["verbatim", "styled"] = Field(
        description="Play exact 'text' verbatim or phrase 'directive' statelessly."
    )
    text: str | None = Field(
        default=None,
        max_length=MAX_TTS_CHARS,
        description="Verbatim text to speak aloud when mode is 'verbatim'.",
    )
    directive: str | None = Field(
        default=None,
        max_length=600,
        description="Directive to phrase aloud when mode is 'styled'.",
    )
    tone: Literal["friendly", "firm", "neutral"] = Field(
        default="neutral",
        description="Speaking tone when mode is 'styled' (also maps to TTS style instructions when explicit instructions are empty).",
    )
    instructions: str = Field(
        default="",
        max_length=MAX_TONE_INSTRUCTION_CHARS,
        description="Optional explicit TTS speaking-style instructions override (e.g. for Qwen3-TTS).",
    )
    include_snapshot: bool = Field(
        default=False,
        description="When mode is 'styled', attach the zone camera snapshot statelessly.",
    )
    if_busy: Literal["skip", "wait"] = Field(
        default="skip",
        description="Behavior when a duplex session is active (never interrupts duplex).",
    )
    context: str = Field(
        default="",
        max_length=1200,
        description="Optional situational context passed to the styled announcement generator.",
    )
    event_id: str | None = Field(
        default=None,
        max_length=160,
        description="Optional idempotency key deduplicated within a bounded TTL window.",
    )

    @model_validator(mode="after")
    def _validate_mode_fields(self) -> AnnounceEventRequest:
        if self.mode == "verbatim":
            if not (self.text or "").strip():
                raise ValueError("text must be non-empty when mode is 'verbatim'")
        elif not (self.directive or "").strip():
            raise ValueError("directive must be non-empty when mode is 'styled'")
        return self


class AnnounceActionResponse(BaseModel):
    """Response for one-way zone announcement requests."""

    ok: bool
    zone_id: str
    announce_id: str | None = None
    spoken_text: str = ""
    detail: str = ""


class StartSessionRequest(BaseModel):
    """Explicitly start a duplex voice session on a configured zone."""

    zone_id: str | None = Field(
        default=None,
        description="Optional target zone ID (defaults to primary zone).",
    )
    trigger_reason: str = Field(
        default="api_session",
        min_length=1,
        max_length=120,
        description="Origin reason label recorded for the session.",
    )
    event_id: str | None = Field(
        default=None,
        description="Optional idempotency key; auto-generated when omitted.",
    )
    context: str = Field(
        default="",
        max_length=300,
        description="Optional trusted context note appended to this session's environment context.",
    )

    @field_validator("trigger_reason")
    @classmethod
    def _strip_trigger_reason(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("trigger_reason must not be empty")
        return clean


class ZoneInfo(BaseModel):
    """Public non-secret voice zone configuration and active status."""

    zone_id: str
    display_name: str
    priority: int
    capabilities: list[Literal["duplex", "announce"]]
    half_duplex_mode: bool
    aec_stream_delay_ms: int
    aec_render_lead_ms: int
    post_playback_echo_tail_ms: int
    ha_door_sensor_entity: str | None = None
    ha_camera_entity: str | None = None
    notification_prefix: str | None = None
    llm_model: str | None = None
    tts_model: str | None = None
    tts_voice: str | None = None
    active: bool = False


class ZoneListResponse(BaseModel):
    """Configured voice zones and active duplex session ownership."""

    default_zone_id: str
    active_session_id: str | None = None
    active_zone_id: str | None = None
    zones: list[ZoneInfo]


class SessionSummaryItem(BaseModel):
    """Read-only summary of an active or recent voice session."""

    session_id: str
    zone_id: str
    trigger_reason: str
    started_at_utc: str
    ended_at_utc: str | None = None
    end_reason: str | None = None
    turn_count: int = 0
    notified: bool = False
    barge_in_count: int = 0
    last_first_audio_ms: float | None = None


class RecentSessionsResponse(BaseModel):
    """Active and recent voice session summaries plus dropped SSE counter."""

    active_session_id: str | None = None
    dropped_events: int = 0
    sessions: list[SessionSummaryItem]


class OwnerActionRequest(BaseModel):
    """Send an owner quick-action or custom spoken reply to an active doorbell session."""

    session_id: str = Field(min_length=1, description="Active session ID to target.")
    action: Literal[
        "WAIT",
        "ASK_REASON",
        "LEAVE",
        "REPLY",
        "STOP",
        "DOORBELL_AI_WAIT",
        "DOORBELL_AI_ASK_REASON",
        "DOORBELL_AI_LEAVE",
        "DOORBELL_AI_REPLY",
        "DOORBELL_AI_STOP",
    ] = Field(description="Owner action verb.")
    reply_text: str = Field(
        default="",
        description="Verbatim text to speak aloud when action is REPLY / DOORBELL_AI_REPLY.",
    )

    @model_validator(mode="after")
    def _require_reply_text_for_reply(self) -> OwnerActionRequest:
        if self.action in {"REPLY", "DOORBELL_AI_REPLY"} and not self.reply_text.strip():
            raise ValueError("reply_text must be non-empty when action is REPLY")
        return self


class ContextUpdateRequest(BaseModel):
    """Set or clear a keyed runtime context note injected into future sessions."""

    note: str = Field(
        default="",
        max_length=300,
        description="Trusted environment note (e.g. expected delivery or house mode); empty clears.",
    )
    ttl_seconds: float | None = Field(
        default=None,
        gt=0.0,
        le=86400.0,
        description="Optional auto-expiry in seconds (up to 24h); omit for no expiry.",
    )


class ContextListResponse(BaseModel):
    """Active (non-expired) keyed runtime context entries."""

    entries: dict[str, dict[str, Any]]


class EventActionResponse(BaseModel):
    """Standard OpenAPI response for inbound trigger and control events."""

    ok: bool
    active_session_id: str | None = None
    detail: str = ""


def _configure_package_logging() -> None:
    pkg_logger = logging.getLogger("home_voice_agent")
    if pkg_logger.level == logging.NOTSET:
        pkg_logger.setLevel(logging.INFO)
    if not pkg_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        pkg_logger.addHandler(handler)


def create_app(
    *,
    settings: Settings | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    _configure_package_logging()
    cfg = settings or Settings()
    metrics = AgentMetrics(passive_mode=cfg.passive_mode)
    event_bus = EventBus(event_log_path=cfg.event_log_path)
    aec_pool = WarmAecWorkerPool(
        command=cfg.aec_worker_command,
        stream_delay_ms=cfg.aec_stream_delay_ms,
        require_native_engine=cfg.aec_require_native_engine,
    )
    readyz_cache: dict[str, Any] = {"checked_at": 0.0, "payload": None, "status_code": 503}
    readyz_lock = asyncio.Lock()
    active_engine_ref: dict[str, VoiceEngine | None] = {"engine": None}

    async def evaluate_readiness(*, max_age_seconds: float = 2.0) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        if (
            readyz_cache["payload"] is not None
            and (now - readyz_cache["checked_at"]) < max_age_seconds
        ):
            return int(readyz_cache["status_code"]), readyz_cache["payload"]
        async with readyz_lock:
            now = time.monotonic()
            if (
                readyz_cache["payload"] is not None
                and (now - readyz_cache["checked_at"]) < max_age_seconds
            ):
                return int(readyz_cache["status_code"]), readyz_cache["payload"]
            try:
                if cfg.inference_backend == "rocm":
                    rocm_lock = load_rocm_lock(cfg.rocm_lock_path)
                    speech_base = cfg.rocm_speech_url.rstrip("/")
                    llm_base = cfg.rocm_llm_url.rstrip("/")
                    async with httpx.AsyncClient(
                        transport=http_transport,
                        timeout=httpx.Timeout(3.0),
                    ) as client:
                        speech_resp = await client.get(f"{speech_base}/v1/models")
                        speech_resp.raise_for_status()
                        speech_catalog = speech_resp.json()

                        if llm_base == speech_base:
                            llm_catalog = speech_catalog
                        else:
                            llm_resp = await client.get(f"{llm_base}/v1/models")
                            llm_resp.raise_for_status()
                            llm_catalog = llm_resp.json()

                    backend_verified = verify_live_rocm_models(
                        rocm_lock,
                        speech_models_payload=speech_catalog,
                        llm_models_payload=llm_catalog,
                    )
                    backend_key = "rocm"
                elif cfg.inference_backend == "openai_compat":
                    headers: dict[str, str] = {}
                    if cfg.inference_api_key is not None:
                        key = cfg.inference_api_key.get_secret_value().strip()
                        if key:
                            headers["Authorization"] = f"Bearer {key}"
                    endpoints = {
                        "stt": _normalize_openai_base_url(cfg.stt_url),
                        "llm": _normalize_openai_base_url(cfg.llm_url),
                        "tts": _normalize_openai_base_url(cfg.tts_url),
                    }
                    checked_urls: set[str] = set()
                    async with httpx.AsyncClient(
                        transport=http_transport,
                        headers=headers,
                        timeout=httpx.Timeout(3.0),
                    ) as client:
                        for base_url in endpoints.values():
                            if base_url in checked_urls:
                                continue
                            resp = await client.get(f"{base_url}/v1/models")
                            resp.raise_for_status()
                            body_json = resp.json()
                            if not isinstance(body_json, dict):
                                raise ValueError(
                                    "OpenAI-compatible /v1/models endpoint did not return a JSON object"
                                )
                            checked_urls.add(base_url)
                    backend_verified = {
                        "ok": True,
                        "engine": "openai_compat",
                        "models": {
                            "stt": cfg.stt_model,
                            "llm": cfg.llm_model,
                            "tts": cfg.tts_model,
                        },
                    }
                    backend_key = "openai_compat"
                elif cfg.inference_backend == "loom_omni":
                    omni_base = cfg.loom_omni_url.rstrip("/")
                    speech_base = cfg.loom_speech_url.rstrip("/")
                    coupled_audio: dict[str, Any] | None = None
                    fallback_speech_ready = False
                    async with httpx.AsyncClient(
                        transport=http_transport,
                        timeout=httpx.Timeout(3.0),
                    ) as client:
                        omni_resp = await client.get(f"{omni_base}/v1/models")
                        omni_resp.raise_for_status()
                        omni_catalog = omni_resp.json()
                        omni_ids = {
                            str(m.get("id") or "")
                            for m in (omni_catalog.get("data") or [])
                            if isinstance(m, dict)
                        }
                        if cfg.loom_omni_model not in omni_ids:
                            raise LoomProvenanceError(
                                f"Loom omni model {cfg.loom_omni_model!r} missing from live catalog"
                            )
                        if not cfg.loom_omni_audio_output_enabled:
                            speech_resp = await client.get(f"{speech_base}/v1/models")
                            speech_resp.raise_for_status()
                            fallback_speech_ready = True
                        else:
                            # Probe coupled_audio on Thinker /v1/status first, falling back to /v1/models.
                            try:
                                status_resp = await client.get(f"{omni_base}/v1/status")
                                if status_resp.status_code == 200:
                                    coupled_audio = _extract_coupled_audio(
                                        status_resp.json(), cfg.loom_omni_model
                                    )
                                    if coupled_audio is not None:
                                        coupled_audio["source"] = "status"
                            except (httpx.HTTPError, ValueError):
                                coupled_audio = None
                            if coupled_audio is None:
                                coupled_audio = _extract_coupled_audio(
                                    omni_catalog, cfg.loom_omni_model
                                )
                                if coupled_audio is not None:
                                    coupled_audio["source"] = "models"
                            try:
                                speech_resp = await client.get(f"{speech_base}/v1/models")
                                speech_resp.raise_for_status()
                                fallback_speech_ready = True
                            except httpx.HTTPError:
                                fallback_speech_ready = False
                    if cfg.loom_omni_audio_output_enabled:
                        if cfg.loom_omni_tap_mode == "required" and (
                            coupled_audio is None or not coupled_audio.get("tap_ready")
                        ):
                            raise LoomProvenanceError(
                                "Loom omni coupled_audio tap_ready is false (tap_mode='required')"
                            )
                        if (
                            coupled_audio is not None
                            and not coupled_audio.get("speech_ready")
                            and not fallback_speech_ready
                        ):
                            raise LoomProvenanceError(
                                "Loom omni coupled_audio speech_ready is false and fallback speech is unavailable"
                            )
                    backend_verified = {
                        "ok": True,
                        "engine": "loom_omni",
                        "verified_slots": (
                            ["omni"]
                            if cfg.loom_omni_audio_output_enabled
                            else ["omni", "tts", "stt"]
                        ),
                        "models": {"omni": cfg.loom_omni_model},
                        "tap_mode": cfg.loom_omni_tap_mode,
                        "fallback_speech_ready": fallback_speech_ready,
                    }
                    if coupled_audio is not None:
                        backend_verified["coupled_audio"] = coupled_audio
                    backend_key = "loom_omni"
                elif cfg.inference_backend == "loom_realtime":
                    rt_http = (
                        cfg.loom_realtime_url.replace("wss://", "https://", 1)
                        .replace("ws://", "http://", 1)
                        .split("/v1/", 1)[0]
                        .rstrip("/")
                    )
                    async with httpx.AsyncClient(
                        transport=http_transport,
                        timeout=httpx.Timeout(3.0),
                    ) as client:
                        rt_resp = await client.get(f"{rt_http}/v1/models")
                        rt_resp.raise_for_status()
                        rt_catalog = rt_resp.json()
                        rt_ids = {
                            str(m.get("id") or "")
                            for m in (rt_catalog.get("data") or [])
                            if isinstance(m, dict)
                        }
                        if cfg.loom_realtime_model not in rt_ids:
                            raise LoomProvenanceError(
                                f"Loom realtime model {cfg.loom_realtime_model!r} missing from live catalog"
                            )
                    backend_verified = {
                        "ok": True,
                        "engine": "loom_realtime",
                        "verified_slots": ["realtime"],
                        "models": {"realtime": cfg.loom_realtime_model},
                    }
                    backend_key = "loom_realtime"
                else:
                    loom_lock = load_loom_lock(cfg.loom_lock_path)
                    speech_base = cfg.loom_speech_url.rstrip("/")
                    llm_base = cfg.loom_llm_url.rstrip("/")
                    async with httpx.AsyncClient(
                        transport=http_transport,
                        timeout=httpx.Timeout(3.0),
                    ) as client:
                        speech_resp = await client.get(f"{speech_base}/v1/models")
                        speech_resp.raise_for_status()
                        speech_catalog = speech_resp.json()

                        if llm_base == speech_base:
                            llm_catalog = speech_catalog
                        else:
                            llm_resp = await client.get(f"{llm_base}/v1/models")
                            llm_resp.raise_for_status()
                            llm_catalog = llm_resp.json()

                    backend_verified = verify_live_loom_models(
                        loom_lock,
                        speech_models_payload=speech_catalog,
                        llm_models_payload=llm_catalog,
                    )
                    backend_key = "loom"

                aec_verified = await probe_aec_worker(cfg, pool=aec_pool)
                if active_engine_ref["engine"] is not None:
                    active_engine_ref["engine"].bind_verified_models(backend_verified)
                metrics.ready = True
                stack_summary = resolve_stack_summary(cfg)
                payload: dict[str, Any] = {
                    "ok": True,
                    "passive_mode": cfg.passive_mode,
                    "stack_profile": stack_summary.stack_profile,
                    "inference_backend": cfg.inference_backend,
                    "home_platform": cfg.home_platform,
                    "media_transport": cfg.media_transport,
                    "capabilities": stack_summary.capabilities.model_dump(),
                    backend_key: _sanitize_backend_readiness(backend_verified),
                    "aec": aec_verified,
                }
                status_code = 200
            except (
                LoomProvenanceError,
                RocmProvenanceError,
                AecUnavailableError,
                httpx.HTTPError,
                ValueError,
            ) as exc:
                metrics.ready = False
                payload = {
                    "ok": False,
                    "passive_mode": cfg.passive_mode,
                    "stack_profile": infer_effective_stack_id(cfg),
                    "inference_backend": cfg.inference_backend,
                    "home_platform": cfg.home_platform,
                    "media_transport": cfg.media_transport,
                    "error": _sanitize_readyz_error(exc),
                }
                status_code = 503

            readyz_cache["checked_at"] = time.monotonic()
            readyz_cache["payload"] = payload
            readyz_cache["status_code"] = status_code
            return status_code, payload

    async def verify_ready_for_session() -> bool:
        code, _ = await evaluate_readiness(max_age_seconds=15.0)
        return code == 200

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if cfg.passive_mode:
            try:
                yield
            finally:
                await aec_pool.close()
            return

        platform: HomePlatform
        if cfg.home_platform in {"standalone", "webhook"}:
            platform = StandalonePlatform(
                settings=cfg,
                http_transport=http_transport,
                metrics=metrics,
            )
        else:
            platform = HomeAssistantBridge(
                settings=cfg,
                http_transport=http_transport,
                metrics=metrics,
            )

        zones = load_zones_config(cfg)
        default_zone_id = (
            DEFAULT_ZONE_ID
            if any(z.zone_id == DEFAULT_ZONE_ID for z in zones)
            else zones[0].zone_id
        )
        zone_bridges: dict[str, MediaTransport] = {}
        for z in zones:
            is_default = z.zone_id == default_zone_id
            zone_bridges[z.zone_id] = build_zone_transport(
                z,
                cfg,
                is_default=is_default,
                http_transport=http_transport,
                metrics=metrics,
            )
        go2rtc = zone_bridges[default_zone_id]
        engine: VoiceEngine
        if cfg.inference_backend == "rocm":
            rocm_lock = load_rocm_lock(cfg.rocm_lock_path)
            engine = RocmConversationEngine(
                settings=cfg,
                lock=rocm_lock,
                metrics=metrics,
                http_transport=http_transport,
            )
        elif cfg.inference_backend == "openai_compat":
            engine = OpenAICompatEngine(
                settings=cfg,
                metrics=metrics,
                http_transport=http_transport,
            )
        elif cfg.inference_backend == "loom_omni":
            loom_lock = load_loom_lock(cfg.loom_lock_path)
            engine = LoomOmniEngine(
                settings=cfg,
                lock=loom_lock,
                metrics=metrics,
                http_transport=http_transport,
            )
        elif cfg.inference_backend == "loom_realtime":
            loom_lock = load_loom_lock(cfg.loom_lock_path)
            engine = LoomRealtimeDuplexEngine(
                settings=cfg,
                lock=loom_lock,
                metrics=metrics,
                http_transport=http_transport,
            )
        else:
            loom_lock = load_loom_lock(cfg.loom_lock_path)
            engine = LoomConversationEngine(
                settings=cfg,
                lock=loom_lock,
                metrics=metrics,
                http_transport=http_transport,
            )
        active_engine_ref["engine"] = engine
        code, ready_payload = await evaluate_readiness(max_age_seconds=0.0)
        if code != 200:
            LOGGER.warning("Active startup readiness degraded: %s", ready_payload.get("error"))

        orchestrator = DoorbellOrchestrator(
            settings=cfg,
            ha=platform,
            loom=engine,
            go2rtc=go2rtc,
            metrics=metrics,
            event_bus=event_bus,
            aec_pool=aec_pool,
            readiness_verifier=verify_ready_for_session,
            zones=zones,
            zone_bridges=zone_bridges,
        )
        mqtt_events_active = cfg.mqtt_events_enabled and not cfg.passive_mode
        mqtt_listener = FrigateMqttListener(
            settings=cfg,
            on_event_payload=orchestrator.handle_frigate_event,
            availability_topic=(cfg.mqtt_events_availability_topic if mqtt_events_active else ""),
        )
        mqtt_publisher: MqttEventPublisher | None = None
        if mqtt_events_active:
            mqtt_publisher = MqttEventPublisher(
                publisher=mqtt_listener,
                topic_prefix=cfg.mqtt_events_topic_prefix,
                include_text=cfg.mqtt_events_include_text,
            )
            event_bus.add_sink(mqtt_publisher.handle_event)
        onvif_listener = OnvifButtonListener(
            settings=cfg,
            on_button_pressed=lambda ev_id: orchestrator.handle_button_press(event_id=ev_id),
        )
        app_instance.state.orchestrator = orchestrator
        app_instance.state.platform = platform
        app_instance.state.mqtt_listener = mqtt_listener
        app_instance.state.mqtt_publisher = mqtt_publisher
        warm_task = asyncio.create_task(orchestrator.warm_greeting_cache())
        prefix_warm_task: asyncio.Task[bool] | None = None
        if cfg.inference_backend == "loom" and isinstance(engine, LoomConversationEngine):
            prefix_warm_task = asyncio.create_task(engine.warmup_prefix_cache())
        await platform.start()
        await mqtt_listener.start()
        await onvif_listener.start()
        try:
            yield
        finally:
            active_engine_ref["engine"] = None
            for bg in (warm_task, prefix_warm_task):
                if bg is not None and not bg.done():
                    bg.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await bg
            await onvif_listener.stop()
            await orchestrator.stop_active_session(reason="app_shutdown")
            if mqtt_publisher is not None:
                event_bus.remove_sink(mqtt_publisher.handle_event)
            await mqtt_listener.stop()
            await aec_pool.close()
            for bridge in zone_bridges.values():
                await bridge.aclose()
            await engine.aclose()
            await platform.stop()

    app = FastAPI(
        title="home-voice-agent",
        version=__version__,
        description=(
            "100% local, full-duplex doorbell voice concierge with OpenAPI trigger/control "
            "endpoints and swappable home platform, media transport, and inference backends."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.metrics = metrics
    app.state.event_bus = event_bus
    app.state.aec_pool = aec_pool
    app.state.orchestrator = None
    app.state.platform = None

    @app.get("/healthz", response_model=HealthzResponse, tags=["health"])
    async def healthz() -> HealthzResponse:
        return HealthzResponse(
            ok=True,
            service="home-voice-agent",
            version=__version__,
            passive_mode=cfg.passive_mode,
            stack_profile=infer_effective_stack_id(cfg),
            inference_backend=cfg.inference_backend,
            home_platform=cfg.home_platform,
            media_transport=cfg.media_transport,
        )

    @app.get("/v1/stack", response_model=ResolvedStackSummary, tags=["health"])
    async def stack_status() -> ResolvedStackSummary:
        """Return public, URL- and secret-free active voice stack profile & capabilities."""
        return resolve_stack_summary(cfg)

    @app.get("/readyz", tags=["health"])
    async def readyz() -> JSONResponse:
        status_code, payload = await evaluate_readiness(max_age_seconds=2.0)
        return JSONResponse(status_code=status_code, content=payload)

    @app.get("/metrics", response_class=PlainTextResponse, tags=["health"])
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4",
        )

    def _require_loopback(request: Request) -> None:
        host = request.client.host if request.client is not None else ""
        if host not in _LOOPBACK_HOSTS:
            raise HTTPException(status_code=403, detail="Loopback access only")

    def _require_event_auth(
        request: Request,
        credentials: Annotated[
            HTTPAuthorizationCredentials | None, Depends(_EVENT_BEARER_SCHEME)
        ] = None,
    ) -> None:
        expected = (
            cfg.event_api_token.get_secret_value().strip()
            if cfg.event_api_token is not None
            else ""
        )
        if expected:
            provided = (
                credentials.credentials.strip()
                if credentials is not None and credentials.scheme.lower() == "bearer"
                else ""
            )
            if provided and hmac.compare_digest(
                provided.encode("utf-8"),
                expected.encode("utf-8"),
            ):
                return
            raise HTTPException(
                status_code=403,
                detail="Valid Bearer EVENT_API_TOKEN required",
            )
        host = request.client.host if request.client is not None else ""
        if host in _LOOPBACK_HOSTS:
            return
        raise HTTPException(
            status_code=403,
            detail="Loopback access or configured Bearer EVENT_API_TOKEN required",
        )

    def _require_active_orchestrator() -> DoorbellOrchestrator:
        if cfg.passive_mode:
            raise HTTPException(status_code=503, detail="Agent is in passive_mode")
        orch: DoorbellOrchestrator | None = app.state.orchestrator
        if orch is None:
            raise HTTPException(status_code=503, detail="Orchestrator is not initialized")
        return orch

    @app.post(
        "/v1/events/ring",
        response_model=EventActionResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def event_ring(body: RingEventRequest) -> EventActionResponse:
        """Start a doorbell voice session from any external button, camera, or webhook."""
        orch = _require_active_orchestrator()
        ev_id = (body.event_id or "").strip() or f"{body.source}:{time.time_ns()}"
        try:
            ok, detail = await orch.handle_button_press_detailed(
                event_id=ev_id,
                extra_context=body.context,
                zone_id=body.zone_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if detail == "session_started":
            detail = "ring_accepted"
        elif detail == "blocked":
            detail = "ring_ignored"
        return EventActionResponse(
            ok=ok,
            active_session_id=orch.active_session_id,
            detail=detail,
        )

    @app.post(
        "/v1/events/person",
        response_model=EventActionResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def event_person(body: PersonEventRequest) -> EventActionResponse:
        """Forward a person-detected or person-departed event from any NVR or camera webhook."""
        orch = _require_active_orchestrator()
        try:
            if body.state == "departed":
                stopped = await orch.handle_person_departed(
                    event_id=body.event_id,
                    source=body.source,
                    zone_id=body.zone_id,
                )
                return EventActionResponse(
                    ok=stopped,
                    active_session_id=orch.active_session_id,
                    detail="session_stopped" if stopped else "departure_recorded",
                )
            started, detail = await orch.handle_person_detected_detailed(
                event_id=body.event_id,
                area=body.area,
                dwell_seconds=body.dwell_seconds,
                source=body.source,
                extra_context=body.context,
                zone_id=body.zone_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return EventActionResponse(
            ok=started,
            active_session_id=orch.active_session_id,
            detail=detail,
        )

    @app.post(
        "/v1/events/announce",
        response_model=AnnounceActionResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def event_announce(body: AnnounceEventRequest) -> AnnounceActionResponse:
        """Play a serialized one-way spoken announcement on a zone speaker (zero mic/AEC/VAD)."""
        orch = _require_active_orchestrator()
        try:
            res = await orch.announce(
                zone_id=body.zone_id,
                mode=body.mode,
                text=body.text,
                directive=body.directive,
                tone=body.tone,
                instructions=body.instructions,
                include_snapshot=body.include_snapshot,
                if_busy=body.if_busy,
                context=body.context,
                event_id=body.event_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return AnnounceActionResponse(
            ok=res.ok,
            zone_id=res.zone_id,
            announce_id=res.announce_id,
            spoken_text=res.spoken_text,
            detail=res.detail,
        )

    @app.post(
        "/v1/sessions",
        response_model=EventActionResponse,
        tags=["sessions"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def create_session(body: StartSessionRequest) -> EventActionResponse:
        """Explicitly start a duplex voice session on a configured zone."""
        orch = _require_active_orchestrator()
        try:
            ok, detail = await orch.start_session(
                zone_id=body.zone_id,
                trigger_reason=body.trigger_reason,
                event_id=body.event_id,
                extra_context=body.context,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return EventActionResponse(
            ok=ok,
            active_session_id=orch.active_session_id,
            detail=detail,
        )

    @app.delete(
        "/v1/sessions/{session_id}",
        response_model=EventActionResponse,
        tags=["sessions"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def delete_session(
        session_id: Annotated[
            str, Path(min_length=1, max_length=128, description="Active session ID to stop.")
        ],
        reason: Annotated[
            str,
            Query(min_length=1, max_length=120, description="Stop reason recorded in logs."),
        ] = "external_stop",
    ) -> EventActionResponse:
        """Stop an active duplex voice session by ID."""
        orch = _require_active_orchestrator()
        stopped = await orch.stop_session_by_id(session_id, reason=reason)
        return EventActionResponse(
            ok=stopped,
            active_session_id=orch.active_session_id,
            detail="session_stopped" if stopped else "not_active_session",
        )

    @app.get(
        "/v1/events/stream",
        tags=["observability"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def stream_events(
        request: Request,
        session_id: Annotated[
            str | None, Query(max_length=128, description="Optional session_id filter.")
        ] = None,
        zone_id: Annotated[
            str | None, Query(max_length=64, description="Optional zone_id filter.")
        ] = None,
        replay: Annotated[
            int, Query(ge=0, le=200, description="Number of recent events to replay on connect.")
        ] = 20,
    ) -> StreamingResponse:
        """Read-only SSE stream of structured public lifecycle events (works in PASSIVE_MODE)."""
        if not event_bus.has_subscriber_capacity():
            raise HTTPException(
                status_code=503,
                detail="Maximum concurrent SSE subscribers reached",
            )
        clean_session = (session_id or "").strip() or None
        clean_zone = (zone_id or "").strip() or None

        def _format_sse(ev: Any) -> str:
            ev_name = str(ev.event_type).replace("\r", "").replace("\n", "")
            payload = json.dumps(ev.to_dict(), separators=(",", ":"), default=str)
            return f"id: {ev.seq}\nevent: {ev_name}\ndata: {payload}\n\n"

        async def _event_gen() -> AsyncIterator[str]:
            queue: asyncio.Queue[Any] | None = None
            try:
                queue, history = event_bus.subscribe(
                    session_id=clean_session,
                    zone_id=clean_zone,
                    replay=replay,
                )
                for ev in history:
                    yield _format_sse(ev)
                while not await request.is_disconnected():
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield _format_sse(ev)
            finally:
                if queue is not None:
                    event_bus.unsubscribe(queue)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get(
        "/v1/sessions/recent",
        response_model=RecentSessionsResponse,
        tags=["observability"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def recent_sessions() -> RecentSessionsResponse:
        """Return bounded active and recent session summaries (works in PASSIVE_MODE)."""
        orch: DoorbellOrchestrator | None = app.state.orchestrator
        return RecentSessionsResponse(
            active_session_id=orch.active_session_id if orch is not None else None,
            dropped_events=event_bus.dropped_count,
            sessions=[SessionSummaryItem(**item) for item in event_bus.recent_sessions()],
        )

    @app.get(
        "/v1/zones",
        response_model=ZoneListResponse,
        tags=["zones"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def list_zones() -> ZoneListResponse:
        """List configured voice zones and active duplex session ownership."""
        orch = _require_active_orchestrator()
        active_zone = orch.active_zone_id
        return ZoneListResponse(
            default_zone_id=orch.default_zone_id,
            active_session_id=orch.active_session_id,
            active_zone_id=active_zone,
            zones=[
                ZoneInfo(**z.to_public_dict(active=(z.zone_id == active_zone)))
                for z in orch.list_zones()
            ],
        )

    @app.get(
        "/v1/context",
        response_model=ContextListResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def list_runtime_context() -> ContextListResponse:
        """List active (non-expired) keyed runtime context notes."""
        _require_active_orchestrator()
        platform: HomePlatform | None = app.state.platform
        return ContextListResponse(
            entries=platform.list_runtime_context() if platform is not None else {}
        )

    @app.put(
        "/v1/context/{key}",
        response_model=EventActionResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def update_runtime_context(
        key: Annotated[str, Path(pattern=CONTEXT_KEY_PATTERN, description="Context entry key.")],
        body: ContextUpdateRequest,
    ) -> EventActionResponse:
        """Set or clear a keyed runtime context note with optional TTL."""
        orch = _require_active_orchestrator()
        platform: HomePlatform | None = app.state.platform
        if platform is not None:
            try:
                platform.set_runtime_context(key, body.note, ttl_seconds=body.ttl_seconds)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return EventActionResponse(
            ok=True,
            active_session_id=orch.active_session_id,
            detail="context_updated" if body.note.strip() else "context_cleared",
        )

    @app.delete(
        "/v1/context/{key}",
        response_model=EventActionResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def delete_runtime_context(
        key: Annotated[str, Path(pattern=CONTEXT_KEY_PATTERN, description="Context entry key.")],
    ) -> EventActionResponse:
        """Remove a keyed runtime context note."""
        orch = _require_active_orchestrator()
        platform: HomePlatform | None = app.state.platform
        deleted = platform.delete_runtime_context(key) if platform is not None else False
        return EventActionResponse(
            ok=deleted,
            active_session_id=orch.active_session_id,
            detail="context_deleted" if deleted else "not_found",
        )

    @app.post(
        "/v1/events/door",
        response_model=EventActionResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def event_door(body: DoorEventRequest) -> EventActionResponse:
        """Report physical door open/close state (immediately stops active session when opened)."""
        orch = _require_active_orchestrator()
        try:
            await orch.handle_door_state_change(is_open=body.open, zone_id=body.zone_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return EventActionResponse(
            ok=True,
            active_session_id=orch.active_session_id,
            detail="door_open" if body.open else "door_closed",
        )

    @app.post(
        "/v1/events/owner-action",
        response_model=EventActionResponse,
        tags=["events"],
        dependencies=[Depends(_require_event_auth)],
    )
    async def event_owner_action(body: OwnerActionRequest) -> EventActionResponse:
        """Deliver an owner quick-action (WAIT, ASK_REASON, LEAVE, REPLY, STOP) to an active session."""
        orch = _require_active_orchestrator()
        verb = _SHORT_ACTION_TO_VERB.get(body.action, body.action)
        accepted = await orch.handle_owner_action(body.session_id, verb, body.reply_text)
        return EventActionResponse(
            ok=accepted,
            active_session_id=orch.active_session_id,
            detail=verb if accepted else "ignored",
        )

    @app.get("/v1/debug/session", tags=["debug"])
    async def debug_session(request: Request) -> dict[str, Any]:
        _require_loopback(request)
        orch: DoorbellOrchestrator | None = app.state.orchestrator
        if orch is None:
            return {
                "passive_mode": cfg.passive_mode,
                "active_session_id": None,
            }
        return orch.debug_snapshot()

    @app.post("/v1/debug/ring", tags=["debug"])
    async def debug_ring(request: Request) -> dict[str, Any]:
        _require_loopback(request)
        orch = _require_active_orchestrator()
        ok = await orch.handle_button_press(event_id=f"debug_ring:{time.time_ns()}")
        return {
            "ok": ok,
            "active_session_id": orch.active_session_id,
            "snapshot": orch.debug_snapshot(),
        }

    @app.post("/v1/debug/stop", tags=["debug"])
    async def debug_stop(request: Request) -> dict[str, Any]:
        _require_loopback(request)
        orch: DoorbellOrchestrator | None = app.state.orchestrator
        if orch is not None:
            await orch.stop_active_session(reason="debug_stop")
        return {
            "ok": True,
            "active_session_id": orch.active_session_id if orch is not None else None,
        }

    return app


app = create_app()
