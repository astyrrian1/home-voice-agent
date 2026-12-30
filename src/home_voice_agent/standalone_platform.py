"""Zero-Home-Assistant standalone & generic JSON webhook HomePlatform implementation."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from .loom_text import OccupantNotification
from .metrics import AgentMetrics
from .ports import RuntimeContextStore
from .settings import Settings

LOGGER = logging.getLogger(__name__)


class StandalonePlatform:
    """Self-contained HomePlatform requiring zero Home Assistant dependencies.

    Tracks door/enable interlocks in memory (updatable via HTTP `/v1/events/*`) and optionally
    POSTs structured JSON events to `WEBHOOK_URL` (e.g. ntfy, Pushover, Node-RED, Slack, custom UI).
    """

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
        self.settings = settings
        self._http_transport = http_transport
        self._metrics = metrics
        self._client: httpx.AsyncClient | None = None
        self.ai_enabled: bool = True
        self.door_open: bool = False
        self.occupants_home_count: int = 1
        self._door_cooldown_until: float = 0.0
        self._runtime_context = RuntimeContextStore()
        self.on_door_opened = on_door_opened
        self.on_ai_disabled = on_ai_disabled
        self.on_button_pressed = on_button_pressed
        self.on_owner_action = on_owner_action

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers = {"Content-Type": "application/json"}
            if self.settings.webhook_token is not None:
                tok = self.settings.webhook_token.get_secret_value().strip()
                if tok:
                    headers["Authorization"] = f"Bearer {tok}"
            self._client = httpx.AsyncClient(
                transport=self._http_transport,
                headers=headers,
                timeout=httpx.Timeout(self.settings.webhook_timeout_seconds),
            )
        return self._client

    async def start(self) -> None:
        webhook_configured = bool(self.settings.webhook_url.strip())
        if self.settings.home_platform == "webhook" and not webhook_configured:
            LOGGER.warning(
                "HOME_PLATFORM=webhook is configured without WEBHOOK_URL; outbound notifications will be skipped"
            )
        LOGGER.info(
            "Started StandalonePlatform (home_platform=%s, webhook_configured=%s)",
            self.settings.home_platform,
            webhook_configured,
        )

    async def stop(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def is_door_cooldown_active(self) -> bool:
        return self.door_cooldown_remaining_seconds() > 0.0

    def is_door_blocking_triggers(self) -> bool:
        return self.door_open or self.is_door_cooldown_active()

    def door_cooldown_remaining_seconds(self) -> float:
        return max(0.0, self._door_cooldown_until - time.monotonic())

    async def set_door_open(self, is_open: bool) -> None:
        """Update door contact state from HTTP `/v1/events/door` and enforce cooldown/teardown."""
        was_open = self.door_open
        self.door_open = bool(is_open)
        if self.door_open:
            self._door_cooldown_until = (
                time.monotonic() + self.settings.door_activity_cooldown_seconds
            )
            if not was_open and self.on_door_opened is not None:
                await self.on_door_opened()
        elif was_open:
            self._door_cooldown_until = (
                time.monotonic() + self.settings.door_activity_cooldown_seconds
            )

    async def set_ai_enabled(self, enabled: bool) -> None:
        was_enabled = self.ai_enabled
        self.ai_enabled = bool(enabled)
        if was_enabled and not self.ai_enabled and self.on_ai_disabled is not None:
            await self.on_ai_disabled()

    def set_runtime_context(self, key: str, note: str, *, ttl_seconds: float | None = None) -> None:
        self._runtime_context.set(key, note, ttl_seconds=ttl_seconds)

    def delete_runtime_context(self, key: str) -> bool:
        return self._runtime_context.delete(key)

    def list_runtime_context(self) -> dict[str, dict[str, Any]]:
        return self._runtime_context.snapshot()

    def build_environment_context_note(self, *, now_utc: datetime | None = None) -> str:
        utc_now = now_utc or datetime.now(UTC)
        tz_name = self.settings.local_timezone.strip()
        if tz_name:
            try:
                local_dt = utc_now.astimezone(ZoneInfo(tz_name))
            except ZoneInfoNotFoundError:
                local_dt = utc_now.astimezone()
        else:
            local_dt = utc_now.astimezone()
        hour = local_dt.hour
        if 5 <= hour < 12:
            period = "morning"
        elif 12 <= hour < 17:
            period = "afternoon"
        elif 17 <= hour < 21:
            period = "evening"
        else:
            period = "night"
        hour_12 = local_dt.strftime("%I").lstrip("0") or "12"
        ampm = local_dt.strftime("%p")
        date_str = f"{local_dt.strftime('%A')}, {local_dt.strftime('%b')} {local_dt.day}"
        parts = [f"Local time: {date_str}, {hour_12}:{local_dt.strftime('%M')} {ampm} ({period})."]
        parts.extend(self._runtime_context.active_notes())
        return " ".join(parts)

    async def fetch_camera_snapshot(self) -> bytes | None:
        return None

    async def _post_webhook(self, event: str, payload: dict[str, Any]) -> None:
        url = self.settings.webhook_url.strip()
        if self.settings.passive_mode or not self.ai_enabled or not url:
            return
        body = {
            "event": event,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            **payload,
        }
        try:
            resp = await self._get_client().post(url, json=body)
            resp.raise_for_status()
        except Exception as exc:
            if self._metrics is not None:
                self._metrics.record_ha_notify_failure("webhook")
            LOGGER.warning("Standalone webhook POST failed for %s: %s", event, exc)

    async def dispatch_session_started(
        self,
        *,
        session_id: str,
        trigger_reason: str,
    ) -> None:
        await self._post_webhook(
            "session_started",
            {"session_id": session_id, "trigger_reason": trigger_reason},
        )

    async def dispatch_live_transcript_update(
        self,
        *,
        session_id: str,
        transcript_lines: list[str],
        session_ended: bool = False,
        ended_summary: str = "",
    ) -> None:
        await self._post_webhook(
            "session_ended" if session_ended else "live_transcript",
            {
                "session_id": session_id,
                "transcript_lines": list(transcript_lines),
                "session_ended": session_ended,
                "ended_summary": ended_summary,
            },
        )

    async def dispatch_visitor_summary(
        self,
        *,
        session_id: str,
        notification: OccupantNotification,
        transcript_lines: list[str] | None = None,
    ) -> None:
        await self._post_webhook(
            "visitor_summary",
            {
                "session_id": session_id,
                "visitor_name": notification.visitor_name,
                "affiliation": notification.affiliation,
                "purpose": notification.purpose,
                "announcement": notification.announcement,
                "urgent": notification.urgent,
                "summary": notification.format_summary(),
                "transcript_lines": list(transcript_lines or []),
            },
        )

    async def dispatch_clear_session_notification(self, *, session_id: str) -> None:
        await self._post_webhook("session_cleared", {"session_id": session_id})
