from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote, urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import websockets

from .loom_engine import OccupantNotification
from .loom_text import sanitize_indoor_announcement
from .metrics import AgentMetrics
from .ports import RuntimeContextStore
from .prompts import load_prompt_catalog
from .settings import Settings

LOGGER = logging.getLogger(__name__)
INVALID_HA_STATES = frozenset({"unknown", "unavailable", "none", ""})
HA_WS_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
HA_RETRY_BACKOFF_SECONDS = 0.25
SUBSCRIPTION_ID_STATES = 2
SUBSCRIPTION_ID_ACTIONS = 3

_WEATHER_CONDITION_LABELS: dict[str, str] = {
    "clear-night": "clear night",
    "cloudy": "cloudy",
    "exceptional": "unusual weather",
    "fog": "foggy",
    "hail": "hail",
    "lightning": "lightning",
    "lightning-rainy": "thunderstorms",
    "partlycloudy": "partly cloudy",
    "pouring": "heavy rain",
    "rainy": "rainy",
    "snowy": "snowy",
    "snowy-rainy": "wintry mix",
    "sunny": "sunny",
    "windy": "windy",
    "windy-variant": "windy",
}


def _optional_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _format_weather_condition(raw: str) -> str:
    slug = raw.strip().lower()
    if not slug or slug in INVALID_HA_STATES:
        return ""
    return _WEATHER_CONDITION_LABELS.get(slug, slug.replace("-", " ").replace("_", " "))


def _is_door_open_state(raw_state: str) -> bool:
    return raw_state.strip().lower() in {"on", "open"}


def _parse_ha_iso_timestamp(raw_ts: str) -> datetime | None:
    cleaned = raw_ts.strip()
    if not cleaned:
        return None
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _recent_door_close_utc_from_history(
    history_payload: object,
    *,
    now_utc: datetime,
) -> tuple[bool, datetime | None]:
    """Inspect HA /api/history/period payload to distinguish real open->close from sensor flaps.

    Returns ``(verified, last_activity_utc)``:
    - ``(True, None)`` when history is present and contains zero open states (e.g. ``unavailable <-> off`` flap).
    - ``(True, dt)`` when an open state was observed; ``dt`` is the timestamp of the last open->non-open transition
      (or ``now_utc`` if the last recorded state is still open).
    - ``(False, None)`` when history is empty/unparseable so the caller can fail closed to ``last_changed``.
    """
    if not isinstance(history_payload, list) or not history_payload:
        return False, None
    series_obj: object = history_payload[0]
    if not isinstance(series_obj, list) or not series_obj:
        return False, None

    saw_open = False
    currently_open = False
    last_close_utc: datetime | None = None
    saw_valid_entry = False

    for entry_obj in series_obj:
        if not isinstance(entry_obj, dict):
            continue
        saw_valid_entry = True
        raw_state = str(entry_obj.get("state") or "").strip()
        ts = _parse_ha_iso_timestamp(
            str(entry_obj.get("last_changed") or entry_obj.get("last_updated") or "")
        )
        if _is_door_open_state(raw_state):
            saw_open = True
            currently_open = True
            last_close_utc = None
        elif currently_open:
            currently_open = False
            last_close_utc = ts or now_utc

    if not saw_valid_entry:
        return False, None
    if not saw_open:
        return True, None
    if currently_open:
        return True, now_utc
    return True, last_close_utc or now_utc


_CLOUD_TTS_NAME_PREFIXES = (
    "cloud",
    "google_translate",
    "google_cloud",
    "google_say",
    "amazon_polly",
    "polly",
    "elevenlabs",
    "openai",
    "microsoft",
    "azure",
    "edge_tts",
    "watson",
    "voicerss",
    "nabu_casa",
)
_HA_OBJECT_ID_RE = re.compile(r"^[a-z0-9_]+$")
_HA_SERVICE_RE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
_ALLOWED_ANNOUNCE_DOMAINS = frozenset({"tts", "house_communications", "notify", "assist_satellite"})


def _validate_local_tts_providers(providers: tuple[str, ...]) -> tuple[str, ...]:
    if not providers:
        raise ValueError("At least one local TTS provider must be configured")
    normalized: list[str] = []
    for prov in providers:
        clean = prov.strip().lower()
        provider_name = clean.removeprefix("tts.") if clean.startswith("tts.") else ""
        if (
            not provider_name
            or not _HA_OBJECT_ID_RE.fullmatch(provider_name)
            or any(provider_name.startswith(p) for p in _CLOUD_TTS_NAME_PREFIXES)
        ):
            raise ValueError(
                f"Cloud/non-local TTS provider {prov!r} is forbidden; only local HA 'tts.*' providers are allowed"
            )
        normalized.append(clean)
    return tuple(normalized)


def _validate_announce_service(raw_service: str) -> str:
    clean = raw_service.strip().lower() or "tts.speak"
    if not _HA_SERVICE_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid HA_ANNOUNCE_SERVICE {raw_service!r}; expected 'domain.service' with lowercase letters, digits, and underscores"
        )
    domain, service = clean.split(".", 1)
    if domain not in _ALLOWED_ANNOUNCE_DOMAINS:
        raise ValueError(
            f"Disallowed HA_ANNOUNCE_SERVICE domain {domain!r}; allowed domains: {sorted(_ALLOWED_ANNOUNCE_DOMAINS)}"
        )
    if domain == "tts" and any(service.startswith(p) for p in _CLOUD_TTS_NAME_PREFIXES):
        raise ValueError(
            f"Cloud/non-local TTS service {raw_service!r} is forbidden; only local HA TTS services are allowed"
        )
    return clean


_validate_local_halo_tts_providers = _validate_local_tts_providers


class HomeAssistantBridge:
    """Single persistent HA WebSocket listener + bounded REST notifier & local-only announcer."""

    def __init__(
        self,
        *,
        settings: Settings,
        http_transport: httpx.AsyncBaseTransport | None = None,
        metrics: AgentMetrics | None = None,
        on_door_opened: Callable[[], Awaitable[None]] | None = None,
        on_ai_disabled: Callable[[], Awaitable[None]] | None = None,
        on_button_pressed: Callable[[str], Awaitable[Any]] | None = None,
        on_owner_action: Callable[[str, str, str], Awaitable[Any]] | None = None,
    ) -> None:
        _validate_local_halo_tts_providers(settings.ha_local_tts_providers)
        self._announce_service = _validate_announce_service(settings.ha_announce_service)
        self.settings = settings
        self._http_transport = http_transport
        self._metrics = metrics
        self._client: httpx.AsyncClient | None = None
        self.on_door_opened = on_door_opened
        self.on_ai_disabled = on_ai_disabled
        self.on_button_pressed = on_button_pressed
        self.on_owner_action = on_owner_action

        # Fail-closed defaults on cold start before HA state hydrates
        self.ai_enabled: bool = False
        self.door_open: bool = False
        self.last_door_activity_at: float | None = None
        self.occupants_home_count: int = 0
        self.dynamic_announce_media_player: str = ""
        self.ha_timezone: str = ""
        self.sun_state: str = ""
        self.weather_condition: str = ""
        self.weather_temperature: float | None = None
        self.weather_temperature_unit: str = ""
        self.weather_wind_speed: float | None = None
        self.weather_wind_speed_unit: str = ""
        self.dynamic_context_note: str = ""
        self._runtime_context = RuntimeContextStore()

        self._ws_task: asyncio.Task[None] | None = None
        self._callback_tasks: set[asyncio.Task[Any]] = set()
        self._mobile_notify_lock = asyncio.Lock()
        self._closed_session_ids: deque[str] = deque(maxlen=64)
        self._snapshot_pinned_sessions: deque[str] = deque(maxlen=64)
        self._notified_alert_sessions: deque[str] = deque(maxlen=64)
        self._notified_alert_summaries: dict[str, tuple[str, str]] = {}
        self._stop_event = asyncio.Event()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._http_transport,
                timeout=httpx.Timeout(max(2.0, self.settings.ha_notify_timeout_seconds)),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _schedule_callback(self, coro: Coroutine[Any, Any, Any]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        task = loop.create_task(coro)
        self._callback_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._callback_tasks.discard(t)
            if not t.cancelled() and (exc := t.exception()) is not None:
                LOGGER.warning("HA WebSocket callback error: %s", exc)

        task.add_done_callback(_done)

    async def _invoke_button_pressed(self, event_id: str) -> None:
        if self.on_button_pressed is not None:
            await self.on_button_pressed(event_id)

    async def _invoke_owner_action(self, session_id: str, verb: str, reply_text: str) -> None:
        if self.on_owner_action is not None:
            await self.on_owner_action(session_id, verb, reply_text)

    def door_cooldown_remaining_seconds(self, *, now_monotonic: float | None = None) -> float:
        cooldown_s = max(0.0, float(self.settings.door_activity_cooldown_seconds))
        if cooldown_s <= 0.0 or self.last_door_activity_at is None:
            return 0.0
        now_ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        return max(0.0, cooldown_s - max(0.0, now_ts - self.last_door_activity_at))

    def is_door_cooldown_active(self, *, now_monotonic: float | None = None) -> bool:
        return self.door_cooldown_remaining_seconds(now_monotonic=now_monotonic) > 0.0

    def is_door_blocking_triggers(self, *, now_monotonic: float | None = None) -> bool:
        return self.door_open or self.is_door_cooldown_active(now_monotonic=now_monotonic)

    async def set_door_open(self, is_open: bool) -> None:
        """Update door contact state from HTTP `/v1/events/door` and enforce cooldown/teardown."""
        was_open = self.door_open
        self.door_open = bool(is_open)
        if self.door_open:
            self.last_door_activity_at = time.monotonic()
            if not was_open and self.on_door_opened is not None:
                await self.on_door_opened()
        elif was_open:
            self.last_door_activity_at = time.monotonic()

    def _record_door_activity_from_snapshot(
        self,
        *,
        was_door_open: bool,
        last_changed: str,
        raw_state: str = "",
        door_activity_verified: bool = False,
        verified_activity_utc: datetime | None = None,
    ) -> None:
        now_mono = time.monotonic()
        if self.door_open or was_door_open:
            self.last_door_activity_at = now_mono
            return
        if raw_state.strip().lower() in INVALID_HA_STATES:
            return
        if door_activity_verified:
            if verified_activity_utc is None:
                return
            changed_utc: datetime | None = verified_activity_utc
        else:
            changed_utc = _parse_ha_iso_timestamp(last_changed)
        if changed_utc is None:
            return
        age_s = (datetime.now(UTC) - changed_utc).total_seconds()
        cooldown_s = max(0.0, float(self.settings.door_activity_cooldown_seconds))
        if -5.0 <= age_s <= max(cooldown_s, 600.0):
            candidate = now_mono - max(0.0, age_s)
            if self.last_door_activity_at is None or candidate > self.last_door_activity_at:
                self.last_door_activity_at = candidate

    def apply_state_snapshot(
        self,
        states: list[dict[str, Any]],
        *,
        door_activity_verified: bool = False,
        verified_door_activity_utc: datetime | None = None,
    ) -> None:
        was_enabled = self.ai_enabled
        for raw_item in states:
            item_obj: object = raw_item
            if not isinstance(item_obj, dict):
                continue
            entity_id = str(item_obj.get("entity_id") or "")
            raw_state = str(item_obj.get("state") or "").strip()
            raw_attrs = item_obj.get("attributes")
            attrs = raw_attrs if isinstance(raw_attrs, dict) else None
            was_door_open = self.door_open
            self._update_tracked_entity(entity_id, raw_state, attrs)
            if entity_id == self.settings.ha_door_sensor_entity:
                self._record_door_activity_from_snapshot(
                    was_door_open=was_door_open,
                    last_changed=str(item_obj.get("last_changed") or ""),
                    raw_state=raw_state,
                    door_activity_verified=door_activity_verified,
                    verified_activity_utc=verified_door_activity_utc,
                )
        if self.door_open and self.on_door_opened is not None:
            self._schedule_callback(self._invoke_door_opened())
        elif was_enabled and not self.ai_enabled and self.on_ai_disabled is not None:
            self._schedule_callback(self._invoke_ai_disabled())

    async def _invoke_door_opened(self) -> None:
        if self.on_door_opened is not None:
            await self.on_door_opened()

    async def _invoke_ai_disabled(self) -> None:
        if self.on_ai_disabled is not None:
            await self.on_ai_disabled()

    def set_runtime_context(self, key: str, note: str, *, ttl_seconds: float | None = None) -> None:
        self._runtime_context.set(key, note, ttl_seconds=ttl_seconds)

    def delete_runtime_context(self, key: str) -> bool:
        return self._runtime_context.delete(key)

    def list_runtime_context(self) -> dict[str, dict[str, Any]]:
        return self._runtime_context.snapshot()

    def _update_tracked_entity(
        self,
        entity_id: str,
        raw_state: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        lower = raw_state.lower()
        if entity_id == self.settings.ha_enabled_entity:
            self.ai_enabled = lower == "on"
        elif entity_id == self.settings.ha_door_sensor_entity:
            self.door_open = _is_door_open_state(raw_state)
        elif entity_id == self.settings.ha_zone_home_entity:
            if lower in INVALID_HA_STATES:
                self.occupants_home_count = 0
            else:
                try:
                    self.occupants_home_count = max(0, int(float(raw_state)))
                except ValueError:
                    self.occupants_home_count = 0
        elif (
            self.settings.ha_announce_media_player_entity
            and entity_id == self.settings.ha_announce_media_player_entity
        ):
            candidate = raw_state.strip()
            if lower not in INVALID_HA_STATES and candidate.startswith("media_player."):
                self.dynamic_announce_media_player = candidate
            else:
                self.dynamic_announce_media_player = ""
        elif self.settings.ha_sun_entity and entity_id == self.settings.ha_sun_entity:
            self.sun_state = "" if lower in INVALID_HA_STATES else lower
        elif self.settings.ha_weather_entity and entity_id == self.settings.ha_weather_entity:
            if lower in INVALID_HA_STATES:
                self.weather_condition = ""
                self.weather_temperature = None
                self.weather_temperature_unit = ""
                self.weather_wind_speed = None
                self.weather_wind_speed_unit = ""
            else:
                self.weather_condition = lower
                attrs = attributes or {}
                self.weather_temperature = _optional_float(attrs.get("temperature"))
                self.weather_temperature_unit = str(attrs.get("temperature_unit") or "").strip()
                self.weather_wind_speed = _optional_float(attrs.get("wind_speed"))
                self.weather_wind_speed_unit = str(attrs.get("wind_speed_unit") or "").strip()
        elif self.settings.ha_context_entity and entity_id == self.settings.ha_context_entity:
            self.dynamic_context_note = (
                "" if lower in INVALID_HA_STATES else " ".join(raw_state.split()).strip()[:300]
            )

    def build_environment_context_note(self, *, now_utc: datetime | None = None) -> str:
        """Build a concise single-line local time, sun, and weather context note for prefill."""
        tz_name = (self.settings.local_timezone or self.ha_timezone or "").strip()
        ref_utc = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
        local_dt: datetime
        if tz_name:
            try:
                local_dt = ref_utc.astimezone(ZoneInfo(tz_name))
            except ZoneInfoNotFoundError:
                LOGGER.warning("Unknown timezone %r; falling back to system local time", tz_name)
                local_dt = ref_utc.astimezone()
        else:
            local_dt = ref_utc.astimezone()

        hour = local_dt.hour
        if 5 <= hour < 12:
            daypart = "morning"
        elif 12 <= hour < 17:
            daypart = "afternoon"
        elif 17 <= hour < 21:
            daypart = "evening"
        else:
            daypart = "night"

        if self.sun_state == "below_horizon":
            sun_note = f"{daypart}, sun below horizon"
        elif self.sun_state == "above_horizon":
            sun_note = f"{daypart}, sun above horizon"
        else:
            sun_note = daypart

        hour_12 = local_dt.hour % 12 or 12
        am_pm = "AM" if local_dt.hour < 12 else "PM"
        day_label = (
            f"{local_dt.strftime('%A, %b')} {local_dt.day}, {hour_12}:{local_dt.minute:02d} {am_pm}"
        )
        parts = [f"Local time: {day_label} ({sun_note})."]

        weather_bits: list[str] = []
        cond = _format_weather_condition(self.weather_condition)
        if cond:
            weather_bits.append(cond)
        if self.weather_temperature is not None:
            temp_val = round(self.weather_temperature)
            unit = self.weather_temperature_unit or "°F"
            weather_bits.append(f"{temp_val}{unit}")
        if self.weather_wind_speed is not None and self.weather_wind_speed >= 0.5:
            wind_val = round(self.weather_wind_speed)
            wind_unit = self.weather_wind_speed_unit or "mph"
            weather_bits.append(f"wind {wind_val} {wind_unit}")
        if weather_bits:
            parts.append(f"Outdoor weather: {', '.join(weather_bits)}.")
        if self.dynamic_context_note:
            parts.append(self.dynamic_context_note)
        parts.extend(self._runtime_context.active_notes())
        return " ".join(parts)

    async def hydrate_tracked_states(self) -> None:
        """Fetch only the tracked entities (plus HA timezone when unconfigured) over REST."""
        if self.settings.passive_mode or self.settings.ha_token is None:
            return
        headers = {"Authorization": f"Bearer {self.settings.ha_token.get_secret_value()}"}
        base = self.settings.ha_base_url.rstrip("/")
        client = self._get_client()
        hydrate_ids = [
            eid
            for eid in (
                self.settings.ha_enabled_entity,
                self.settings.ha_door_sensor_entity,
                self.settings.ha_zone_home_entity,
                self.settings.ha_sun_entity,
                self.settings.ha_weather_entity,
                self.settings.ha_context_entity,
                self.settings.ha_announce_media_player_entity,
            )
            if eid.strip()
        ]
        snapshots: list[dict[str, Any]] = []
        for eid in hydrate_ids:
            try:
                resp = await client.get(f"{base}/api/states/{eid}", headers=headers, timeout=2.0)
                if resp.status_code == 200:
                    payload = resp.json()
                    if isinstance(payload, dict):
                        snapshots.append(payload)
            except httpx.HTTPError as exc:
                LOGGER.warning("Initial HA state fetch for %s failed (%s)", eid, exc)
        if not self.settings.local_timezone.strip():
            try:
                cfg_resp = await client.get(f"{base}/api/config", headers=headers, timeout=2.0)
                if cfg_resp.status_code == 200:
                    cfg_payload = cfg_resp.json()
                    if isinstance(cfg_payload, dict) and isinstance(
                        cfg_payload.get("time_zone"), str
                    ):
                        self.ha_timezone = cfg_payload["time_zone"].strip()
            except httpx.HTTPError as exc:
                LOGGER.warning("Initial HA /api/config timezone fetch failed (%s)", exc)
        door_activity_verified = False
        verified_door_activity_utc: datetime | None = None
        cooldown_s = max(0.0, float(self.settings.door_activity_cooldown_seconds))
        door_eid = self.settings.ha_door_sensor_entity.strip()
        if door_eid and cooldown_s > 0.0:
            door_snap = next(
                (item for item in snapshots if str(item.get("entity_id") or "") == door_eid),
                None,
            )
            if door_snap is not None:
                raw_door_state = str(door_snap.get("state") or "").strip()
                if (
                    not _is_door_open_state(raw_door_state)
                    and raw_door_state.lower() not in INVALID_HA_STATES
                ):
                    changed_utc = _parse_ha_iso_timestamp(str(door_snap.get("last_changed") or ""))
                    now_utc = datetime.now(UTC)
                    if (
                        changed_utc is not None
                        and -5.0 <= (now_utc - changed_utc).total_seconds() <= cooldown_s
                    ):
                        start_iso = (now_utc - timedelta(seconds=cooldown_s + 5.0)).isoformat()
                        history_url = (
                            f"{base}/api/history/period/{quote(start_iso, safe='')}"
                            f"?filter_entity_id={quote(door_eid, safe='')}"
                            "&minimal_response=1&no_attributes=1"
                        )
                        try:
                            hist_resp = await client.get(history_url, headers=headers, timeout=2.0)
                            if hist_resp.status_code == 200:
                                (
                                    door_activity_verified,
                                    verified_door_activity_utc,
                                ) = _recent_door_close_utc_from_history(
                                    hist_resp.json(), now_utc=now_utc
                                )
                                if door_activity_verified and verified_door_activity_utc is None:
                                    LOGGER.info(
                                        "Ignoring recent last_changed on %s during hydration: "
                                        "HA history shows no open state in the last %.0fs (sensor flap)",
                                        door_eid,
                                        cooldown_s,
                                    )
                        except (httpx.HTTPError, ValueError) as exc:
                            LOGGER.warning(
                                "HA history check for %s failed (%s); falling back to last_changed",
                                door_eid,
                                exc,
                            )

        if snapshots:
            self.apply_state_snapshot(
                snapshots,
                door_activity_verified=door_activity_verified,
                verified_door_activity_utc=verified_door_activity_utc,
            )

    async def start(self) -> None:
        if self.settings.passive_mode or self.settings.ha_token is None:
            return
        self._stop_event.clear()
        await self.hydrate_tracked_states()
        self._ws_task = asyncio.create_task(self._ws_supervisor_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._ws_task is not None:
            self._ws_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ws_task
            self._ws_task = None
        for task in list(self._callback_tasks):
            task.cancel()
        if self._callback_tasks:
            await asyncio.gather(*self._callback_tasks, return_exceptions=True)
        self._callback_tasks.clear()
        await self.aclose()

    def _ws_url(self) -> str:
        parsed = urlparse(self.settings.ha_base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/api/websocket"

    async def _ws_supervisor_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                await self._run_ws_session()
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.warning(
                    "HA WebSocket disconnected (%s); reconnecting in %.1fs", exc, backoff
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                backoff = min(15.0, backoff * 2.0)

    def _tracked_entity_ids(self) -> tuple[str, ...]:
        return tuple(
            eid.strip()
            for eid in (
                self.settings.ha_enabled_entity,
                self.settings.ha_door_sensor_entity,
                self.settings.ha_visitor_button_entity,
                self.settings.ha_zone_home_entity,
                self.settings.ha_sun_entity,
                self.settings.ha_weather_entity,
                self.settings.ha_context_entity,
                self.settings.ha_announce_media_player_entity,
            )
            if eid.strip()
        )

    async def _run_ws_session(self) -> None:
        assert self.settings.ha_token is not None
        token = self.settings.ha_token.get_secret_value()
        async with websockets.connect(
            self._ws_url(),
            ping_interval=20,
            ping_timeout=10,
            max_size=HA_WS_MAX_MESSAGE_BYTES,
        ) as ws:
            first = json.loads(await ws.recv())
            if first.get("type") != "auth_required":
                raise RuntimeError(f"Unexpected HA WS greeting: {first}")
            await ws.send(json.dumps({"type": "auth", "access_token": token}))
            auth_res = json.loads(await ws.recv())
            if auth_res.get("type") != "auth_ok":
                raise RuntimeError("HA WebSocket authentication failed")

            await self.hydrate_tracked_states()
            await ws.send(
                json.dumps(
                    {
                        "id": SUBSCRIPTION_ID_STATES,
                        "type": "subscribe_trigger",
                        "trigger": {
                            "platform": "state",
                            "entity_id": list(self._tracked_entity_ids()),
                        },
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "id": SUBSCRIPTION_ID_ACTIONS,
                        "type": "subscribe_events",
                        "event_type": "mobile_app_notification_action",
                    }
                )
            )

            async for raw in ws:
                msg = json.loads(raw)
                msg_type = msg.get("type")
                if msg_type == "result":
                    msg_id = msg.get("id")
                    if msg_id in {
                        SUBSCRIPTION_ID_STATES,
                        SUBSCRIPTION_ID_ACTIONS,
                    } and not msg.get("success", False):
                        raise RuntimeError(
                            f"HA WebSocket subscription {msg_id} rejected: {msg.get('error')}"
                        )
                    continue
                if msg_type == "event":
                    sub_id = msg.get("id")
                    event = msg.get("event")
                    if isinstance(event, dict):
                        await self._handle_ws_event(event, subscription_id=sub_id)

    def _apply_entity_transition(
        self,
        *,
        entity_id: str,
        old_val: str,
        new_val: str,
        attributes: dict[str, Any] | None = None,
        ctx_id: str = "",
        last_changed: str = "",
    ) -> None:
        was_enabled = self.ai_enabled
        was_door_open = self.door_open
        self._update_tracked_entity(entity_id, new_val, attributes)

        if entity_id == self.settings.ha_door_sensor_entity:
            old_open = _is_door_open_state(old_val)
            if self.door_open or was_door_open != self.door_open or old_open != self.door_open:
                self.last_door_activity_at = time.monotonic()

        if (
            entity_id == self.settings.ha_enabled_entity
            and was_enabled
            and not self.ai_enabled
            and self.on_ai_disabled is not None
        ):
            self._schedule_callback(self._invoke_ai_disabled())
        elif (
            entity_id == self.settings.ha_door_sensor_entity
            and self.door_open
            and not _is_door_open_state(old_val)
            and self.on_door_opened is not None
        ):
            self._schedule_callback(self._invoke_door_opened())
        elif (
            entity_id == self.settings.ha_visitor_button_entity
            and new_val.lower() == "on"
            and old_val.lower() != "on"
            and self.on_button_pressed is not None
        ):
            event_id = f"ha_button:{ctx_id or last_changed}"
            self._schedule_callback(self._invoke_button_pressed(event_id))

    async def _handle_ws_event(
        self,
        event: dict[str, Any],
        *,
        subscription_id: Any = None,
    ) -> None:
        variables = event.get("variables")
        if isinstance(variables, dict) and isinstance(variables.get("trigger"), dict):
            trig = variables["trigger"]
            entity_id = str(trig.get("entity_id") or "")
            to_state_obj = trig.get("to_state")
            if not isinstance(to_state_obj, dict):
                return
            new_val = str(to_state_obj.get("state") or "").strip()
            from_state_obj = (
                trig.get("from_state") if isinstance(trig.get("from_state"), dict) else {}
            )
            old_val = str(from_state_obj.get("state") or "").strip()
            ctx_obj = to_state_obj.get("context")
            ctx_id = str(ctx_obj.get("id") or "") if isinstance(ctx_obj, dict) else ""
            last_changed = str(to_state_obj.get("last_changed") or "")
            raw_attrs = to_state_obj.get("attributes")
            attrs = raw_attrs if isinstance(raw_attrs, dict) else None
            self._apply_entity_transition(
                entity_id=entity_id,
                old_val=old_val,
                new_val=new_val,
                attributes=attrs,
                ctx_id=ctx_id,
                last_changed=last_changed,
            )
            return

        del subscription_id
        ev_type = str(event.get("event_type") or "")
        raw_data = event.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}

        if ev_type == "mobile_app_notification_action":
            if self.on_owner_action is None:
                return
            raw_action = str(data.get("action") or "").strip()
            reply_text = str(data.get("reply_text") or "").strip()
            if raw_action == "REPLY":
                tag = str(data.get("tag") or "").strip()
                if not tag.startswith("doorbell_ai_") or not reply_text:
                    return
                session_id = (
                    tag.removeprefix("doorbell_ai_")
                    .removesuffix("_notify")
                    .removesuffix("_urgent")
                    .strip()
                )
                if not session_id:
                    return
                self._schedule_callback(
                    self._invoke_owner_action(session_id, "DOORBELL_AI_REPLY", reply_text)
                )
                return
            if not raw_action.startswith("DOORBELL_AI_"):
                return
            verb, _, session_id = raw_action.partition("|")
            self._schedule_callback(
                self._invoke_owner_action(session_id.strip(), verb.strip(), reply_text)
            )

    async def fetch_camera_snapshot(self) -> bytes | None:
        if self.settings.passive_mode or self.settings.ha_token is None or not self.ai_enabled:
            return None
        headers = {"Authorization": f"Bearer {self.settings.ha_token.get_secret_value()}"}
        url = (
            f"{self.settings.ha_base_url.rstrip('/')}"
            f"/api/camera_proxy/{self.settings.ha_camera_entity}"
        )
        params: dict[str, str] | None = None
        if self.settings.snapshot_max_width > 0:
            w = int(self.settings.snapshot_max_width)
            params = {"width": str(w), "height": str(max(1, round(w * 3 / 4)))}
        client = self._get_client()
        try:
            resp = await client.get(url, headers=headers, params=params, timeout=2.0)
            if resp.status_code == 200 and resp.content:
                return resp.content
            LOGGER.warning(
                "Doorbell snapshot fetch for %s returned HTTP %d",
                self.settings.ha_camera_entity,
                resp.status_code,
            )
        except httpx.HTTPError as exc:
            LOGGER.warning("Doorbell snapshot fetch skipped (%s)", exc)
        return None

    def _mobile_notify_targets(self) -> list[str]:
        return [
            svc.strip() for svc in self.settings.ha_mobile_notify_service.split(",") if svc.strip()
        ]

    def _action_buttons(self, session_id: str) -> list[dict[str, str]]:
        return [
            {"action": "REPLY", "title": "Reply..."},
            {"action": f"DOORBELL_AI_WAIT|{session_id}", "title": "Have them wait"},
            {"action": f"DOORBELL_AI_LEAVE|{session_id}", "title": "Ask to leave"},
            {"action": f"DOORBELL_AI_STOP|{session_id}", "title": "End session"},
        ]

    def _camera_proxy_image_url(self) -> str:
        camera_entity = self.settings.ha_camera_entity.strip()
        return f"/api/camera_proxy/{camera_entity}" if camera_entity else ""

    def _can_dispatch_notifications(self) -> bool:
        return (
            not self.settings.passive_mode
            and self.settings.ha_token is not None
            and self.ai_enabled
        )

    def _mobile_notify_data(
        self,
        session_id: str,
        *,
        tag_suffix: str = "",
        alert_once: bool = False,
        channel: str = "Doorbell Alerts",
        actions: list[dict[str, str]] | None = None,
        image_url: str = "",
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "tag": f"doorbell_ai_{session_id}{tag_suffix}",
            "group": f"doorbell_ai_{session_id}",
            "channel": channel,
            "importance": "high",
            "ttl": 0,
            "priority": "high",
        }
        if alert_once:
            data["alert_once"] = True
        if actions is not None:
            data["actions"] = actions
        if image_url:
            data["image"] = image_url
        return data

    async def _broadcast_mobile_notify(self, payload: dict[str, Any]) -> None:
        await asyncio.gather(
            *(self._call_service_bounded(svc, payload) for svc in self._mobile_notify_targets()),
            return_exceptions=True,
        )

    async def dispatch_session_started(
        self,
        *,
        session_id: str,
        trigger_reason: str,
    ) -> None:
        """Send immediate actionable mobile push with clean human copy + porch camera snapshot."""
        if not self._can_dispatch_notifications():
            return
        if not self.settings.ha_notifications_enabled:
            LOGGER.info(
                "Skipping HA notification for %s (HA_NOTIFICATIONS_ENABLED=false)", session_id
            )
            return
        async with self._mobile_notify_lock:
            if session_id in self._closed_session_ids or not self._can_dispatch_notifications():
                return
            catalog = load_prompt_catalog(settings=self.settings)
            if trigger_reason == "physical_button_edge":
                title = catalog.doorbell_rang_title
                message = catalog.doorbell_rang_body
            else:
                title = catalog.visitor_detected_title
                message = catalog.visitor_detected_body
            data = self._mobile_notify_data(
                session_id,
                actions=self._action_buttons(session_id),
                image_url=self._camera_proxy_image_url(),
            )
            await self._broadcast_mobile_notify({"title": title, "message": message, "data": data})

    async def dispatch_clear_session_notification(
        self,
        *,
        session_id: str,
    ) -> None:
        """Dismiss a silent session's mobile notification so stale banners never linger."""
        if not self._can_dispatch_notifications() or not self.settings.ha_notifications_enabled:
            return
        if session_id not in self._closed_session_ids:
            self._closed_session_ids.append(session_id)
        async with self._mobile_notify_lock:
            if not self._can_dispatch_notifications():
                return
            clear_tags = [f"doorbell_ai_{session_id}"]
            if session_id in self._notified_alert_sessions:
                clear_tags.append(f"doorbell_ai_{session_id}_notify")
                clear_tags.append(f"doorbell_ai_{session_id}_urgent")
            if session_id in self._snapshot_pinned_sessions:
                clear_tags.append(f"doorbell_ai_{session_id}_snap")
            await asyncio.gather(
                *(
                    self._call_service_bounded(
                        svc,
                        {"message": "clear_notification", "data": {"tag": tag}},
                    )
                    for tag in clear_tags
                    for svc in self._mobile_notify_targets()
                ),
                return_exceptions=True,
            )

    @staticmethod
    def _format_transcript_lines(
        transcript_lines: list[str],
        *,
        max_lines: int = 24,
        max_chars: int = 2400,
    ) -> str:
        cleaned = [
            " ".join(line.split())
            for line in transcript_lines[-max_lines:]
            if isinstance(line, str) and line.strip()
        ]
        if not cleaned:
            return ""
        joined = "\n".join(cleaned)
        if len(joined) <= max_chars:
            return joined
        # Drop oldest whole lines first so speaker labels and words stay intact
        prefix = "…\n"
        budget = max(1, max_chars - len(prefix))
        kept: list[str] = []
        total = 0
        for line in reversed(cleaned):
            sep = 1 if kept else 0
            if total + sep + len(line) <= budget:
                kept.append(line)
                total += sep + len(line)
            else:
                break
        if kept:
            kept.reverse()
            return prefix + "\n".join(kept)
        return "…" + cleaned[-1][-(max_chars - 1) :]

    async def dispatch_live_transcript_update(
        self,
        *,
        session_id: str,
        transcript_lines: list[str],
        session_ended: bool = False,
        ended_summary: str = "",
    ) -> None:
        """Update the tagged mobile notification in place with live reply & visitor STT lines."""
        if not self._can_dispatch_notifications():
            return
        if not self.settings.ha_notifications_enabled:
            LOGGER.info(
                "Skipping HA live transcript update for %s (HA_NOTIFICATIONS_ENABLED=false)",
                session_id,
            )
            return
        if session_ended and session_id not in self._closed_session_ids:
            self._closed_session_ids.append(session_id)
        async with self._mobile_notify_lock:
            if (
                not session_ended and session_id in self._closed_session_ids
            ) or not self._can_dispatch_notifications():
                return
            catalog = load_prompt_catalog(settings=self.settings)
            formatted = self._format_transcript_lines(transcript_lines)
            if formatted:
                joined = formatted
            elif session_ended and ended_summary.strip():
                joined = ended_summary.strip()
            else:
                joined = (
                    "Session ended." if session_ended else "Reply sent. Listening for visitor..."
                )

            # Keep full-width camera photo on a companion grouped notification (_snap) so the
            # main tagged notification stays in BigTextStyle (full expandable multi-line transcript).
            image_url = self._camera_proxy_image_url()
            if image_url and formatted:
                await self._pin_snapshot_if_needed(
                    session_id=session_id,
                    catalog=catalog,
                    image_url=image_url,
                )
            data = self._mobile_notify_data(
                session_id,
                alert_once=True,
                actions=[] if session_ended else self._action_buttons(session_id),
                image_url="" if formatted else image_url,
            )
            await self._broadcast_mobile_notify(
                {
                    "title": catalog.ended_title if session_ended else catalog.live_reply_title,
                    "message": joined,
                    "data": data,
                }
            )
            if session_ended and session_id in self._notified_alert_sessions:
                _orig_title, orig_msg = self._notified_alert_summaries.get(
                    session_id,
                    (catalog.summary_title, ended_summary.strip() or joined),
                )
                notify_data = self._mobile_notify_data(
                    session_id,
                    tag_suffix="_notify",
                    alert_once=True,
                    actions=[],
                    image_url="" if "\n\n" in orig_msg else image_url,
                )
                await self._broadcast_mobile_notify(
                    {
                        "title": catalog.ended_title,
                        "message": orig_msg,
                        "data": notify_data,
                    }
                )

    def _remember_notified_alert(self, session_id: str, title: str, message: str) -> None:
        if session_id not in self._notified_alert_sessions:
            if (
                self._notified_alert_sessions.maxlen is not None
                and len(self._notified_alert_sessions) >= self._notified_alert_sessions.maxlen
            ):
                evicted = self._notified_alert_sessions.popleft()
                self._notified_alert_summaries.pop(evicted, None)
            self._notified_alert_sessions.append(session_id)
        self._notified_alert_summaries[session_id] = (title, message)

    async def _pin_snapshot_if_needed(
        self,
        *,
        session_id: str,
        catalog: Any,
        image_url: str,
    ) -> None:
        """Post the companion full-width snapshot notification once per session (caller holds _mobile_notify_lock)."""
        if session_id in self._snapshot_pinned_sessions:
            return
        self._snapshot_pinned_sessions.append(session_id)
        await self._broadcast_mobile_notify(
            {
                "title": catalog.summary_title,
                "message": "Front door camera snapshot",
                "data": self._mobile_notify_data(
                    session_id,
                    tag_suffix="_snap",
                    alert_once=True,
                    image_url=image_url,
                ),
            }
        )

    async def dispatch_visitor_summary(
        self,
        *,
        session_id: str,
        notification: OccupantNotification,
        transcript_lines: list[str] | None = None,
    ) -> None:
        """Fan out mobile actionable notify, Signal alert, and strictly local Qwen/Piper announcement."""
        if not self._can_dispatch_notifications():
            return
        if not self.settings.ha_notifications_enabled:
            LOGGER.info(
                "Skipping HA notification for %s (HA_NOTIFICATIONS_ENABLED=false)", session_id
            )
            return

        catalog = load_prompt_catalog(settings=self.settings)
        summary_msg = notification.format_summary()
        transcript_block = (
            self._format_transcript_lines(
                transcript_lines,
                max_chars=max(200, 2400 - len(summary_msg) - 2),
            )
            if transcript_lines
            else ""
        )
        mobile_msg = f"{summary_msg}\n\n{transcript_block}" if transcript_block else summary_msg

        image_url = self._camera_proxy_image_url()
        alert_channel = "Doorbell Urgent" if notification.urgent else "Doorbell Alerts"
        mobile_payload = {
            "title": catalog.summary_title,
            "message": mobile_msg,
            "data": self._mobile_notify_data(
                session_id,
                tag_suffix="_urgent" if notification.urgent else "_notify",
                alert_once=False,
                channel=alert_channel,
                actions=self._action_buttons(session_id),
                image_url="" if transcript_block else image_url,
            ),
        }

        async def _send_mobile_summary() -> None:
            async with self._mobile_notify_lock:
                if session_id in self._closed_session_ids or not self._can_dispatch_notifications():
                    return
                if image_url and transcript_block:
                    await self._pin_snapshot_if_needed(
                        session_id=session_id,
                        catalog=catalog,
                        image_url=image_url,
                    )
                self._remember_notified_alert(session_id, catalog.summary_title, mobile_msg)
                await self._broadcast_mobile_notify(mobile_payload)

        tasks: list[Coroutine[Any, Any, Any]] = [_send_mobile_summary()]
        if self.settings.ha_signal_notify_service:
            signal_message = (
                f"{catalog.signal_prefix} {summary_msg}" if catalog.signal_prefix else summary_msg
            )
            tasks.append(
                self._call_service_bounded(
                    self.settings.ha_signal_notify_service,
                    {"message": signal_message},
                )
            )
        safe_announcement = sanitize_indoor_announcement(notification.announcement)
        target_announce_player = self.effective_announce_media_player()
        if self.occupants_home_count > 0 and safe_announcement and target_announce_player:
            providers = list(_validate_local_tts_providers(self.settings.ha_local_tts_providers))
            announce_timeout = (
                self.settings.ha_announce_timeout_seconds
                if self.settings.ha_notify_timeout_seconds >= 1.0
                else self.settings.ha_notify_timeout_seconds
            )
            announce_service = _validate_announce_service(self.settings.ha_announce_service)
            if announce_service == "house_communications.speak":
                announce_payload: dict[str, Any] = {
                    "entity_id": target_announce_player,
                    "message": safe_announcement,
                    "providers": providers,
                }
            elif announce_service == "tts.speak":
                announce_payload = {
                    "entity_id": providers[0],
                    "media_player_entity_id": target_announce_player,
                    "message": safe_announcement,
                }
            else:
                announce_payload = {
                    "entity_id": target_announce_player,
                    "message": safe_announcement,
                }
            tasks.append(
                self._call_service_bounded(
                    announce_service,
                    announce_payload,
                    timeout_override=announce_timeout,
                )
            )
        else:
            LOGGER.info(
                "Skipping indoor voice speak for %s (occupants_home_count=%d)",
                session_id,
                self.occupants_home_count,
            )
        await asyncio.gather(*tasks, return_exceptions=True)

    def effective_announce_media_player(self) -> str:
        """Return the HA-configured broadcast speaker if valid, else the static fallback."""
        if self.dynamic_announce_media_player:
            return self.dynamic_announce_media_player
        return self.settings.ha_announce_media_player.strip()

    async def _call_service_bounded(
        self,
        service_full: str,
        payload: dict[str, Any],
        *,
        timeout_override: float | None = None,
    ) -> bool:
        if self.settings.passive_mode or self.settings.ha_token is None:
            return False
        clean_service = service_full.strip().lower()
        if not _HA_SERVICE_RE.fullmatch(clean_service):
            LOGGER.warning("Refusing invalid HA service identifier: %r", service_full)
            if self._metrics is not None:
                self._metrics.record_ha_notify_failure(service_full)
            return False
        domain, service = clean_service.split(".", 1)
        url = f"{self.settings.ha_base_url.rstrip('/')}/api/services/{domain}/{service}"
        headers = {"Authorization": f"Bearer {self.settings.ha_token.get_secret_value()}"}
        timeout_s = (
            timeout_override
            if timeout_override is not None
            else self.settings.ha_notify_timeout_seconds
        )
        client = self._get_client()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        for attempt in range(2):
            remaining = deadline - loop.time()
            if remaining <= 0.05:
                break
            try:
                async with asyncio.timeout(remaining):
                    resp = await client.post(url, headers=headers, json=payload, timeout=remaining)
                if resp.status_code < 400:
                    return True
                if resp.status_code >= 500 and attempt == 0 and (deadline - loop.time()) > 0.35:
                    LOGGER.warning(
                        "Bounded HA call %s returned HTTP %d; retrying once in %.2fs",
                        service_full,
                        resp.status_code,
                        HA_RETRY_BACKOFF_SECONDS,
                    )
                    await asyncio.sleep(HA_RETRY_BACKOFF_SECONDS)
                    continue
                LOGGER.warning(
                    "Bounded HA call %s returned HTTP %d: %s",
                    service_full,
                    resp.status_code,
                    resp.text[:200],
                )
                break
            except httpx.TransportError as exc:
                if attempt == 0 and (deadline - loop.time()) > 0.35:
                    LOGGER.warning(
                        "Bounded HA call %s transport error (%s); retrying once in %.2fs",
                        service_full,
                        str(exc) or type(exc).__name__,
                        HA_RETRY_BACKOFF_SECONDS,
                    )
                    await asyncio.sleep(HA_RETRY_BACKOFF_SECONDS)
                    continue
                LOGGER.warning(
                    "Bounded HA call %s timed out or failed (%s)",
                    service_full,
                    str(exc) or type(exc).__name__,
                )
                break
            except (TimeoutError, httpx.HTTPError) as exc:
                detail = str(exc) or type(exc).__name__
                LOGGER.warning("Bounded HA call %s timed out or failed (%s)", service_full, detail)
                break
        if self._metrics is not None:
            self._metrics.record_ha_notify_failure(service_full)
        return False
