from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import yaml

from .dsp import normalize_go2rtc_audio_rtsp_url
from .webrtc_transport import extract_go2rtc_stream_name

if TYPE_CHECKING:
    from .settings import Settings

ZoneCapability = Literal["duplex", "announce"]
MediaTransportKind = Literal["go2rtc", "rtsp_direct", "null"]
DEFAULT_ZONE_ID = "front_door"
VALID_ZONE_CAPABILITIES: frozenset[str] = frozenset({"duplex", "announce"})
VALID_MEDIA_TRANSPORTS: frozenset[str] = frozenset({"go2rtc", "rtsp_direct", "null"})
ZONE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
TALK_STREAM_PATTERN = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


def _validate_optional_http_url(raw: str | None, *, field_name: str, zone_id: str) -> str:
    if raw is None:
        return ""
    clean = raw.strip()
    if not clean:
        return ""
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be an http(s) URL")
    return clean


@dataclass(frozen=True)
class VoiceZoneConfig:
    """Brand-agnostic configuration for a single voice I/O zone."""

    zone_id: str
    display_name: str
    priority: int = 100
    capabilities: frozenset[ZoneCapability] = field(
        default_factory=lambda: frozenset({"duplex", "announce"})
    )
    go2rtc_rtsp_url: str = ""
    go2rtc_talk_stream: str = ""
    go2rtc_snapshot_stream: str = ""
    media_transport: MediaTransportKind | None = None
    snapshot_url: str = ""
    talk_webhook_url: str = ""
    aec_stream_delay_ms: int = 160
    aec_render_lead_ms: int = 360
    post_playback_echo_tail_ms: int = 1350
    half_duplex_mode: bool = False
    ha_door_sensor_entity: str | None = None
    ha_camera_entity: str | None = None
    notification_prefix: str | None = None
    prompt_overlay_path: Path | None = None
    llm_model: str | None = None
    tts_model: str | None = None
    tts_voice: str | None = None
    tts_instructions: str | None = None
    tts_atempo: float | None = None
    tts_supports_instructions: bool | None = None

    def __post_init__(self) -> None:
        if not ZONE_ID_PATTERN.fullmatch(self.zone_id):
            raise ValueError(f"Invalid zone_id {self.zone_id!r}")
        if not self.display_name.strip():
            raise ValueError(f"Zone {self.zone_id!r} display_name must not be empty")
        if not self.capabilities:
            raise ValueError(f"Zone {self.zone_id!r} must declare at least one capability")
        invalid_caps = set(self.capabilities) - VALID_ZONE_CAPABILITIES
        if invalid_caps:
            raise ValueError(
                f"Zone {self.zone_id!r} has unsupported capabilities: {sorted(invalid_caps)}"
            )
        if not (0 <= int(self.aec_stream_delay_ms) <= 500):
            raise ValueError(
                f"Zone {self.zone_id!r} aec_stream_delay_ms must be within [0, 500], "
                f"got {self.aec_stream_delay_ms}"
            )
        if not (0 <= int(self.aec_render_lead_ms) <= 1500):
            raise ValueError(
                f"Zone {self.zone_id!r} aec_render_lead_ms must be within [0, 1500], "
                f"got {self.aec_render_lead_ms}"
            )
        if not (0 <= int(self.post_playback_echo_tail_ms) <= 2500):
            raise ValueError(
                f"Zone {self.zone_id!r} post_playback_echo_tail_ms must be within [0, 2500], "
                f"got {self.post_playback_echo_tail_ms}"
            )
        if self.tts_atempo is not None and not (0.75 <= float(self.tts_atempo) <= 1.50):
            raise ValueError(
                f"Zone {self.zone_id!r} tts_atempo must be within [0.75, 1.50], "
                f"got {self.tts_atempo}"
            )

    def to_public_dict(self, *, active: bool = False) -> dict[str, Any]:
        """Serialize non-secret zone metadata for HTTP API responses."""
        return {
            "zone_id": self.zone_id,
            "display_name": self.display_name,
            "priority": self.priority,
            "capabilities": sorted(self.capabilities),
            "media_transport": self.media_transport,
            "half_duplex_mode": self.half_duplex_mode,
            "aec_stream_delay_ms": self.aec_stream_delay_ms,
            "aec_render_lead_ms": self.aec_render_lead_ms,
            "post_playback_echo_tail_ms": self.post_playback_echo_tail_ms,
            "ha_door_sensor_entity": self.ha_door_sensor_entity,
            "ha_camera_entity": self.ha_camera_entity,
            "notification_prefix": self.notification_prefix,
            "llm_model": self.llm_model,
            "tts_model": self.tts_model,
            "tts_voice": self.tts_voice,
            "active": active,
        }


def default_zone_from_settings(settings: Settings) -> VoiceZoneConfig:
    """Synthesize the default single front_door zone matching legacy Settings behavior."""
    if settings.media_transport == "go2rtc":
        audio_url = settings.audio_input_url.strip() or settings.go2rtc_rtsp_url
        normalized_rtsp = normalize_go2rtc_audio_rtsp_url(audio_url) if audio_url.strip() else ""
        snapshot_stream = settings.go2rtc_snapshot_stream.strip()
        if not snapshot_stream and normalized_rtsp:
            snapshot_stream = extract_go2rtc_stream_name(
                normalized_rtsp,
                go2rtc_base_url=settings.go2rtc_base_url,
            )
        talk_stream = settings.go2rtc_talk_stream
    else:
        audio_url = settings.audio_input_url.strip()
        snapshot_stream = ""
        talk_stream = ""
    snapshot_url = _validate_optional_http_url(
        settings.snapshot_url, field_name="snapshot_url", zone_id=DEFAULT_ZONE_ID
    )
    talk_webhook_url = _validate_optional_http_url(
        settings.media_talk_webhook_url, field_name="talk_webhook_url", zone_id=DEFAULT_ZONE_ID
    )
    return VoiceZoneConfig(
        zone_id=DEFAULT_ZONE_ID,
        display_name="Front Door",
        priority=100,
        capabilities=frozenset({"duplex", "announce"}),
        go2rtc_rtsp_url=audio_url,
        go2rtc_talk_stream=talk_stream,
        go2rtc_snapshot_stream=snapshot_stream,
        media_transport=settings.media_transport,
        snapshot_url=snapshot_url,
        talk_webhook_url=talk_webhook_url,
        aec_stream_delay_ms=settings.aec_stream_delay_ms,
        aec_render_lead_ms=settings.aec_render_lead_ms,
        post_playback_echo_tail_ms=settings.post_playback_echo_tail_ms,
        half_duplex_mode=False,
        ha_door_sensor_entity=settings.ha_door_sensor_entity.strip() or None,
        ha_camera_entity=settings.ha_camera_entity.strip() or None,
        notification_prefix=None,
        prompt_overlay_path=None,
    )


def _optional_str(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _parse_optional_model_str(raw: object, *, field_name: str, zone_id: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be a string")
    text = raw.strip()
    return text or None


def _parse_capabilities(raw: object, *, zone_id: str) -> frozenset[ZoneCapability]:
    if raw is None:
        return frozenset({"duplex", "announce"})
    if not isinstance(raw, (list, tuple, set, frozenset)):
        raise ValueError(f"Zone {zone_id!r} capabilities must be a list")
    parsed: set[ZoneCapability] = set()
    for item in raw:
        cap = str(item).strip().lower()
        if cap == "duplex":
            parsed.add("duplex")
        elif cap == "announce":
            parsed.add("announce")
        else:
            raise ValueError(f"Zone {zone_id!r} has unknown capability {item!r}")
    if not parsed:
        raise ValueError(f"Zone {zone_id!r} capabilities must not be empty")
    return frozenset(parsed)


def _parse_int(raw: object, *, default: int, field_name: str, zone_id: str) -> int:
    if raw is None:
        return int(default)
    if isinstance(raw, bool):
        raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be an integer")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        clean = raw.strip()
        if re.fullmatch(r"[+-]?\d+", clean):
            return int(clean)
    raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be an integer")


def _parse_optional_float(raw: object, *, field_name: str, zone_id: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be a number")
    try:
        value = float(raw) if isinstance(raw, (int, float, str)) else float("nan")
    except ValueError as exc:
        raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be a number") from exc
    if value != value or value in {float("inf"), float("-inf")}:
        raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be a finite number")
    return value


def _parse_optional_bool(raw: object, *, field_name: str, zone_id: str) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    raise ValueError(f"Zone {zone_id!r} field {field_name!r} must be a boolean")


def load_zones_config(settings: Settings) -> tuple[VoiceZoneConfig, ...]:
    """Load zones from ZONES_CONFIG_PATH YAML, or synthesize the default single front_door zone."""
    cfg_path = settings.zones_config_path
    if cfg_path is None:
        return (default_zone_from_settings(settings),)

    resolved_path = Path(cfg_path)
    if not resolved_path.is_file():
        raise ValueError(f"ZONES_CONFIG_PATH file does not exist: {resolved_path}")
    try:
        raw_doc = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in ZONES_CONFIG_PATH {resolved_path}: {exc}") from exc
    if isinstance(raw_doc, dict):
        raw_zones = raw_doc.get("zones")
    elif isinstance(raw_doc, list):
        raw_zones = raw_doc
    else:
        raise ValueError("zones config YAML must be a list or a mapping containing 'zones'")

    if not isinstance(raw_zones, list) or not raw_zones:
        raise ValueError("zones config YAML must contain a non-empty 'zones' list")

    base_dir = resolved_path.parent.resolve()
    zones: list[VoiceZoneConfig] = []
    seen_ids: set[str] = set()
    seen_talk_streams: set[str] = set()
    for idx, entry in enumerate(raw_zones):
        if not isinstance(entry, dict):
            raise ValueError(f"zones[{idx}] must be a mapping")
        zone_id = str(entry.get("zone_id") or "").strip()
        if not zone_id:
            raise ValueError(f"zones[{idx}] is missing required 'zone_id'")
        if zone_id in seen_ids:
            raise ValueError(f"Duplicate zone_id {zone_id!r} in {resolved_path}")
        seen_ids.add(zone_id)

        display_name = str(
            entry.get("display_name") or zone_id.replace("_", " ").replace("-", " ").title()
        ).strip()
        priority = _parse_int(
            entry.get("priority"),
            default=100,
            field_name="priority",
            zone_id=zone_id,
        )
        capabilities = _parse_capabilities(entry.get("capabilities"), zone_id=zone_id)
        raw_transport = _optional_str(entry.get("media_transport"))
        zone_transport: MediaTransportKind | None = None
        if raw_transport is not None:
            norm_transport = raw_transport.lower()
            if norm_transport not in VALID_MEDIA_TRANSPORTS:
                raise ValueError(
                    f"Zone {zone_id!r} has invalid media_transport {raw_transport!r}; "
                    f"expected one of {sorted(VALID_MEDIA_TRANSPORTS)}"
                )
            zone_transport = norm_transport  # type: ignore[assignment]
        effective_transport: MediaTransportKind = zone_transport or settings.media_transport

        audio_input_url = str(
            entry.get("audio_input_url") or entry.get("go2rtc_rtsp_url") or ""
        ).strip()
        if (
            "duplex" in capabilities
            and effective_transport in {"go2rtc", "rtsp_direct"}
            and not audio_input_url
        ):
            raise ValueError(
                f"Zone {zone_id!r} with 'duplex' capability and transport {effective_transport!r} "
                "requires a non-empty 'audio_input_url' (or 'go2rtc_rtsp_url')"
            )
        talk_target = str(entry.get("talk_target") or entry.get("go2rtc_talk_stream") or "").strip()
        if effective_transport == "go2rtc":
            if not talk_target:
                raise ValueError(f"Zone {zone_id!r} requires a non-empty 'go2rtc_talk_stream'")
            if not TALK_STREAM_PATTERN.fullmatch(talk_target):
                raise ValueError(f"Zone {zone_id!r} has invalid go2rtc_talk_stream {talk_target!r}")
            if talk_target in seen_talk_streams:
                raise ValueError(f"Duplicate go2rtc_talk_stream {talk_target!r} in {resolved_path}")
            seen_talk_streams.add(talk_target)

        go2rtc_snapshot_stream = str(entry.get("go2rtc_snapshot_stream") or "").strip()
        if not go2rtc_snapshot_stream and audio_input_url and effective_transport == "go2rtc":
            go2rtc_snapshot_stream = extract_go2rtc_stream_name(
                normalize_go2rtc_audio_rtsp_url(audio_input_url),
                go2rtc_base_url=settings.go2rtc_base_url,
            )
        snapshot_url = _validate_optional_http_url(
            _optional_str(entry.get("snapshot_url")),
            field_name="snapshot_url",
            zone_id=zone_id,
        )
        talk_webhook_url = _validate_optional_http_url(
            _optional_str(entry.get("talk_webhook_url")),
            field_name="talk_webhook_url",
            zone_id=zone_id,
        )
        aec_stream_delay_ms = _parse_int(
            entry.get("aec_stream_delay_ms"),
            default=settings.aec_stream_delay_ms,
            field_name="aec_stream_delay_ms",
            zone_id=zone_id,
        )
        aec_render_lead_ms = _parse_int(
            entry.get("aec_render_lead_ms"),
            default=settings.aec_render_lead_ms,
            field_name="aec_render_lead_ms",
            zone_id=zone_id,
        )
        post_playback_echo_tail_ms = _parse_int(
            entry.get("post_playback_echo_tail_ms"),
            default=settings.post_playback_echo_tail_ms,
            field_name="post_playback_echo_tail_ms",
            zone_id=zone_id,
        )
        raw_half_duplex = entry.get("half_duplex_mode", False)
        if not isinstance(raw_half_duplex, bool):
            raise ValueError(f"Zone {zone_id!r} field 'half_duplex_mode' must be a boolean")
        half_duplex_mode = raw_half_duplex
        overlay_raw = _optional_str(entry.get("prompt_overlay_path"))
        overlay_path: Path | None = None
        if overlay_raw is not None:
            cand = Path(overlay_raw)
            if cand.is_absolute():
                overlay_path = cand.resolve()
            else:
                overlay_path = (base_dir / cand).resolve()
                if not overlay_path.is_relative_to(base_dir):
                    raise ValueError(
                        f"Zone {zone_id!r} prompt_overlay_path escapes config directory: "
                        f"{overlay_raw!r}"
                    )
            if not overlay_path.is_file():
                raise ValueError(
                    f"Zone {zone_id!r} prompt_overlay_path does not exist: {overlay_path}"
                )

        zones.append(
            VoiceZoneConfig(
                zone_id=zone_id,
                display_name=display_name,
                priority=priority,
                capabilities=capabilities,
                go2rtc_rtsp_url=audio_input_url,
                go2rtc_talk_stream=talk_target,
                go2rtc_snapshot_stream=go2rtc_snapshot_stream,
                media_transport=zone_transport,
                snapshot_url=snapshot_url,
                talk_webhook_url=talk_webhook_url,
                aec_stream_delay_ms=aec_stream_delay_ms,
                aec_render_lead_ms=aec_render_lead_ms,
                post_playback_echo_tail_ms=post_playback_echo_tail_ms,
                half_duplex_mode=half_duplex_mode,
                ha_door_sensor_entity=_optional_str(entry.get("ha_door_sensor_entity")),
                ha_camera_entity=_optional_str(entry.get("ha_camera_entity")),
                notification_prefix=_optional_str(entry.get("notification_prefix")),
                prompt_overlay_path=overlay_path,
                llm_model=_parse_optional_model_str(
                    entry.get("llm_model"),
                    field_name="llm_model",
                    zone_id=zone_id,
                ),
                tts_model=_parse_optional_model_str(
                    entry.get("tts_model"),
                    field_name="tts_model",
                    zone_id=zone_id,
                ),
                tts_voice=_optional_str(entry.get("tts_voice")),
                tts_instructions=_optional_str(entry.get("tts_instructions")),
                tts_atempo=_parse_optional_float(
                    entry.get("tts_atempo"),
                    field_name="tts_atempo",
                    zone_id=zone_id,
                ),
                tts_supports_instructions=_parse_optional_bool(
                    entry.get("tts_supports_instructions"),
                    field_name="tts_supports_instructions",
                    zone_id=zone_id,
                ),
            )
        )
    return tuple(zones)
