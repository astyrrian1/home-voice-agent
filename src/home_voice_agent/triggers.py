from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from .settings import Settings

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TriggerDecision:
    kind: str  # "start_session" | "button_pressed" | "person_departed"
    event_id: str
    reason: str


class DoorbellTriggerFilter:
    """Pure, deterministic filter for Frigate MQTT person events and doorbell camera button presses."""

    def __init__(
        self,
        *,
        camera_name: str,
        min_person_area: int = 20000,
        min_dwell_seconds: float = 2.5,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.allowed_cameras = {c.strip() for c in camera_name.split(",") if c.strip()}
        self.min_person_area = max(1, int(min_person_area))
        self.min_dwell_seconds = max(0.0, float(min_dwell_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._seen_person_ids: deque[str] = deque(maxlen=256)
        self._seen_button_ids: deque[str] = deque(maxlen=256)
        self.active_person_ids: set[str] = set()
        self.last_porch_empty_at: float | None = None
        self._last_person_accept_at: float = -1e9

    def suppress_currently_active_persons(self) -> None:
        for event_id in self.active_person_ids:
            if event_id not in self._seen_person_ids:
                self._seen_person_ids.append(event_id)

    def note_session_ended(self, *, now: float | None = None) -> None:
        """Arm the Frigate person cooldown after any session closes so a lingering person doesn't re-ring immediately."""
        ts = time.monotonic() if now is None else float(now)
        self._last_person_accept_at = max(self._last_person_accept_at, ts)
        self.suppress_currently_active_persons()

    def evaluate_person_departed(
        self,
        *,
        event_id: str,
        source: str = "frigate",
        now: float | None = None,
    ) -> TriggerDecision | None:
        clean_id = (event_id or "").strip()
        if not clean_id:
            return None
        ts = time.monotonic() if now is None else float(now)
        was_active = clean_id in self.active_person_ids
        self.active_person_ids.discard(clean_id)
        if was_active and not self.active_person_ids:
            self.last_porch_empty_at = ts
        return TriggerDecision(
            kind="person_departed",
            event_id=clean_id,
            reason=f"{source}_person_end",
        )

    def evaluate_person_detected(
        self,
        *,
        event_id: str,
        area: float,
        dwell_seconds: float,
        ai_enabled: bool,
        door_open: bool,
        door_cooldown_active: bool = False,
        source: str = "frigate",
        now: float | None = None,
    ) -> TriggerDecision | None:
        clean_id = (event_id or "").strip()
        if not clean_id:
            return None
        ts = time.monotonic() if now is None else float(now)
        self.active_person_ids.add(clean_id)
        self.last_porch_empty_at = None

        door_blocked = door_open or door_cooldown_active
        if door_blocked:
            if clean_id not in self._seen_person_ids:
                self._seen_person_ids.append(clean_id)
            return None

        if not ai_enabled:
            return None
        if clean_id in self._seen_person_ids:
            return None
        area_f = float(area)
        dwell_f = float(dwell_seconds)
        if not math.isfinite(area_f) or area_f < self.min_person_area:
            return None
        if not math.isfinite(dwell_f) or dwell_f < self.min_dwell_seconds:
            return None
        if (ts - self._last_person_accept_at) < self.cooldown_seconds:
            return None

        self._seen_person_ids.append(clean_id)
        self._last_person_accept_at = ts
        return TriggerDecision(
            kind="start_session",
            event_id=f"{source}:{clean_id}",
            reason=f"{source}_qualified_person",
        )

    def evaluate_frigate_event(
        self,
        payload: dict[str, Any],
        *,
        ai_enabled: bool,
        door_open: bool,
        door_cooldown_active: bool = False,
        now: float | None = None,
    ) -> TriggerDecision | None:
        event_type = str(payload.get("type") or "").strip().lower()
        raw_after = payload.get("after")
        after: dict[str, Any] = raw_after if isinstance(raw_after, dict) else {}
        camera = str(after.get("camera") or "").strip()
        label = str(after.get("label") or "").strip().lower()
        event_id = str(after.get("id") or "").strip()

        if camera not in self.allowed_cameras or label != "person" or not event_id:
            return None

        if event_type == "end":
            return self.evaluate_person_departed(event_id=event_id, source="frigate", now=now)

        if event_type not in {"new", "update"}:
            return None

        area = _coerce_float(after.get("area"), default=0.0)
        start_time = _coerce_float(after.get("start_time"), default=0.0)
        obs_time = _coerce_float(
            after.get("snapshot_time") or after.get("frame_time") or after.get("end_time"),
            default=start_time,
        )
        dwell = max(0.0, obs_time - start_time) if start_time > 0 else 0.0
        return self.evaluate_person_detected(
            event_id=event_id,
            area=area,
            dwell_seconds=dwell,
            ai_enabled=ai_enabled,
            door_open=door_open,
            door_cooldown_active=door_cooldown_active,
            source="frigate",
            now=now,
        )

    def evaluate_button_press(
        self,
        *,
        event_id: str,
        ai_enabled: bool,
        now: float | None = None,
    ) -> TriggerDecision | None:
        del now
        clean_id = (event_id or "").strip()
        if not ai_enabled or not clean_id:
            return None
        if clean_id in self._seen_button_ids:
            return None
        self._seen_button_ids.append(clean_id)
        return TriggerDecision(
            kind="button_pressed",
            event_id=clean_id,
            reason="physical_button_edge",
        )


class FrigateMqttListener:
    """Async bridge for Frigate MQTT person events and optional lifecycle event publishing."""

    def __init__(
        self,
        *,
        settings: Settings,
        on_event_payload: Callable[[dict[str, Any]], Coroutine[Any, Any, Any]],
        availability_topic: str = "",
    ) -> None:
        self.settings = settings
        self._on_event_payload = on_event_payload
        self.availability_topic = (availability_topic or "").strip()
        self._client: mqtt.Client | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def publish(self, topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> bool:
        """Publish a message safely without raising when disconnected or uninitialized."""
        client = self._client
        if client is None or not topic:
            return False
        try:
            is_connected = getattr(client, "is_connected", None)
            if callable(is_connected) and not is_connected():
                return False
            info = client.publish(topic, payload, qos=qos, retain=retain)
            rc = getattr(info, "rc", mqtt.MQTT_ERR_SUCCESS)
            if rc != mqtt.MQTT_ERR_SUCCESS:
                LOGGER.debug("MQTT publish failed for %s (rc=%s)", topic, rc)
                return False
            return True
        except Exception as exc:
            LOGGER.debug("MQTT publish error for %s: %s", topic, exc)
            return False

    async def start(self) -> None:
        frigate_topic = self.settings.frigate_mqtt_topic.strip()
        has_events_pub = bool(self.settings.mqtt_events_enabled)
        if (
            self.settings.passive_mode
            or not self.settings.frigate_mqtt_host.strip()
            or (not frigate_topic and not has_events_pub)
        ):
            LOGGER.info(
                "Frigate MQTT listener disabled (passive_mode, empty FRIGATE_MQTT_HOST, or no subscribe/publish enabled)"
            )
            return
        self._loop = asyncio.get_running_loop()
        client = mqtt.Client(CallbackAPIVersion.VERSION2, client_id="home-voice-agent")
        if self.settings.frigate_mqtt_username:
            pwd = (
                self.settings.frigate_mqtt_password.get_secret_value()
                if self.settings.frigate_mqtt_password
                else ""
            )
            client.username_pw_set(self.settings.frigate_mqtt_username, pwd)
        if self.availability_topic:
            client.will_set(self.availability_topic, "offline", qos=1, retain=True)

        def _on_connect(c: mqtt.Client, _ud: Any, _flags: Any, rc: Any, _props: Any = None) -> None:
            if rc == 0:
                if frigate_topic:
                    c.subscribe(frigate_topic, qos=0)
                    LOGGER.info(
                        "Connected to Frigate MQTT broker %s:%d; subscribed to %s",
                        self.settings.frigate_mqtt_host,
                        self.settings.frigate_mqtt_port,
                        frigate_topic,
                    )
                else:
                    LOGGER.info(
                        "Connected to MQTT broker %s:%d in publish-only mode",
                        self.settings.frigate_mqtt_host,
                        self.settings.frigate_mqtt_port,
                    )
                if self.availability_topic:
                    c.publish(self.availability_topic, "online", qos=1, retain=True)
            else:
                LOGGER.warning(
                    "Frigate MQTT connection failed on %s:%d (rc=%s)",
                    self.settings.frigate_mqtt_host,
                    self.settings.frigate_mqtt_port,
                    rc,
                )

        def _on_message(_c: mqtt.Client, _ud: Any, msg: mqtt.MQTTMessage) -> None:
            if self._loop is None:
                return
            with contextlib.suppress(Exception):
                payload = json.loads(msg.payload.decode("utf-8"))
                if isinstance(payload, dict):
                    asyncio.run_coroutine_threadsafe(self._on_event_payload(payload), self._loop)

        client.on_connect = _on_connect
        client.on_message = _on_message
        client.connect_async(self.settings.frigate_mqtt_host, self.settings.frigate_mqtt_port, 60)
        client.loop_start()
        self._client = client

    async def stop(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            if self.availability_topic:
                with contextlib.suppress(Exception):
                    is_connected = getattr(client, "is_connected", None)
                    connected = is_connected() if callable(is_connected) else True
                    if connected:
                        info = client.publish(
                            self.availability_topic,
                            "offline",
                            qos=1,
                            retain=True,
                        )
                        wait_for_publish = getattr(info, "wait_for_publish", None)
                        if (
                            getattr(info, "rc", mqtt.MQTT_ERR_SUCCESS) == mqtt.MQTT_ERR_SUCCESS
                            and callable(wait_for_publish)
                        ):
                            await asyncio.to_thread(wait_for_publish, timeout=0.5)
            with contextlib.suppress(Exception):
                client.loop_stop()
                client.disconnect()


def extract_onvif_visitor_press(topic: str, data_items: dict[str, str]) -> bool:
    """Return True when an ONVIF camera PullPoint message represents a physical Visitor button press."""
    lower_topic = (topic or "").lower()
    if "visitor" not in lower_topic:
        return False
    for key, val in data_items.items():
        if key.lower() in {"state", "isvisitor", "visitor"} and str(val).strip().lower() in {
            "true",
            "1",
            "on",
            "active",
            "yes",
        }:
            return True
    return False


class OnvifButtonListener:
    """Optional direct ONVIF camera PullPoint watcher for physical button presses."""

    def __init__(
        self,
        *,
        settings: Settings,
        on_button_pressed: Callable[[str], Awaitable[Any]],
    ) -> None:
        self.settings = settings
        self._on_button_pressed = on_button_pressed
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._pullpoint: Any = None

    async def start(self) -> None:
        if (
            self.settings.passive_mode
            or not self.settings.onvif_enabled
            or not self.settings.onvif_host
        ):
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await asyncio.to_thread(self._unsubscribe_sync)

    async def _poll_loop(self) -> None:
        seq = 0
        while not self._stop.is_set():
            try:
                events = await asyncio.to_thread(self._pull_once_sync)
                for topic, data_map in events:
                    if extract_onvif_visitor_press(topic, data_map):
                        seq += 1
                        await self._on_button_pressed(f"onvif:{int(time.time() * 1000)}:{seq}")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await asyncio.to_thread(self._unsubscribe_sync)
                LOGGER.warning("ONVIF PullPoint poll error (%s); retrying in 3s", exc)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), timeout=3.0)

    def _ensure_pullpoint_sync(self) -> Any:
        if self._pullpoint is not None:
            return self._pullpoint
        from onvif import ONVIFCamera

        pwd = (
            self.settings.onvif_password.get_secret_value() if self.settings.onvif_password else ""
        )
        cam = ONVIFCamera(
            self.settings.onvif_host,
            self.settings.onvif_port,
            self.settings.onvif_username,
            pwd,
            no_cache=True,
        )
        cam.create_events_service()
        self._pullpoint = cam.create_pullpoint_service()
        return self._pullpoint

    def _unsubscribe_sync(self) -> None:
        pp = self._pullpoint
        self._pullpoint = None
        if pp is not None:
            with contextlib.suppress(Exception):
                pp.Unsubscribe()

    def _pull_once_sync(self) -> list[tuple[str, dict[str, str]]]:
        pullpoint = self._ensure_pullpoint_sync()
        resp = pullpoint.PullMessages({"Timeout": "PT5S", "MessageLimit": 10})
        out: list[tuple[str, dict[str, str]]] = []
        for msg in getattr(resp, "NotificationMessage", []) or []:
            topic = str(getattr(getattr(msg, "Topic", None), "_value_1", "") or "")
            data_items: dict[str, str] = {}
            msg_body = getattr(getattr(msg, "Message", None), "_value_1", None)
            data_node = getattr(msg_body, "Data", None)
            for item in getattr(data_node, "SimpleItem", []) or []:
                name = str(getattr(item, "Name", "") or "")
                value = str(getattr(item, "Value", "") or "")
                if name:
                    data_items[name] = value
            out.append((topic, data_items))
        return out


def _coerce_float(val: Any, *, default: float = 0.0) -> float:
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default
