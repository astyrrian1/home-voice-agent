"""Public-protocol-only structured observability event bus and session summaries."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import queue as stdlib_queue
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

_SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "authorization",
    "api_key",
    "apikey",
    "audio_pcm",
    "audio_bytes",
    "raw_audio",
    "pcm",
    "jpeg",
    "image_bytes",
    "cookie",
    "credential",
    "private_key",
)

_SAFE_METRIC_SUFFIXES: tuple[str, ...] = ("_ms", "_seconds", "_count")
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]+")
_BASIC_RE = re.compile(r"(?i)\b(basic)\s+[A-Za-z0-9._~+/=-]+")
_URL_AUTH_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:token|access_token|api_?key|key|password|secret|sig|signature)=)[^&\s]+"
)


class SubscriberLimitError(RuntimeError):
    """Raised when SSE subscriber count exceeds the configured cap."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _scrub_string(value: str) -> str:
    scrubbed = _BEARER_RE.sub(r"\1 [REDACTED]", value)
    scrubbed = _BASIC_RE.sub(r"\1 [REDACTED]", scrubbed)
    scrubbed = _URL_AUTH_RE.sub(r"\1[REDACTED]@", scrubbed)
    return _QUERY_SECRET_RE.sub(r"\1[REDACTED]", scrubbed)


def _is_sensitive_key(key: str) -> bool:
    k_low = key.lower()
    if k_low == "first_audio_ms" or k_low.endswith(_SAFE_METRIC_SUFFIXES):
        return False
    return any(frag in k_low for frag in _SENSITIVE_KEY_FRAGMENTS)


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, (bytes, bytearray, memoryview)):
        return None
    if isinstance(val, dict):
        return _sanitize_data(val)
    if isinstance(val, (list, tuple)):
        out: list[Any] = []
        for item in val:
            if isinstance(item, (bytes, bytearray, memoryview)):
                continue
            out.append(_sanitize_value(item))
        return out
    if isinstance(val, str):
        return _scrub_string(val)
    if val is None or isinstance(val, (bool, int, float)):
        return val
    return _scrub_string(str(val))


def _sanitize_data(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {}
    safe: dict[str, Any] = {}
    for key, val in raw.items():
        k_str = str(key)
        if _is_sensitive_key(k_str):
            continue
        if isinstance(val, (bytes, bytearray, memoryview)):
            continue
        safe[k_str] = _sanitize_value(val)
    return safe


@dataclass(frozen=True)
class ObservabilityEvent:
    """Single immutable structured lifecycle event emitted over SSE / JSONL."""

    seq: int
    ts_utc: str
    correlation_id: str
    session_id: str | None
    turn_id: int | None
    zone_id: str | None
    event_type: str
    data: dict[str, Any] = field(default_factory=dict)

    def matches(
        self,
        *,
        session_id: str | None = None,
        zone_id: str | None = None,
    ) -> bool:
        if session_id and self.session_id != session_id:
            return False
        return not (zone_id and self.zone_id != zone_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "source": "home_voice_agent",
            "seq": self.seq,
            "ts_utc": self.ts_utc,
            "correlation_id": self.correlation_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "zone_id": self.zone_id,
            "event_type": self.event_type,
            "data": self.data,
        }


@dataclass
class SessionSummary:
    """Bounded read-only summary for GET /v1/sessions/recent."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "zone_id": self.zone_id,
            "trigger_reason": self.trigger_reason,
            "started_at_utc": self.started_at_utc,
            "ended_at_utc": self.ended_at_utc,
            "end_reason": self.end_reason,
            "turn_count": self.turn_count,
            "notified": self.notified,
            "barge_in_count": self.barge_in_count,
            "last_first_audio_ms": self.last_first_audio_ms,
        }


@dataclass
class _Subscriber:
    queue: asyncio.Queue[ObservabilityEvent]
    session_id: str | None
    zone_id: str | None


class _AsyncJsonlWriter:
    """Off-loop bounded JSONL sink with single-init mkdir and error backoff."""

    def __init__(self, path: Path, *, max_queue: int = 256) -> None:
        self._path = path
        self._queue: stdlib_queue.Queue[str | None] = stdlib_queue.Queue(maxsize=max_queue)
        self._dir_ready = False
        self._backoff_until = 0.0
        self._consecutive_errors = 0
        self._disabled = False
        self._thread = threading.Thread(target=self._run, name="hva-event-log", daemon=True)
        self._started = False

    def enqueue(self, line: str) -> None:
        if self._disabled:
            return
        if not self._started:
            self._started = True
            self._thread.start()
        if self._queue.full():
            with contextlib.suppress(stdlib_queue.Empty):
                self._queue.get_nowait()
        with contextlib.suppress(stdlib_queue.Full):
            self._queue.put_nowait(line)

    def flush(self, *, timeout: float = 0.5) -> None:
        if not self._started:
            return
        deadline = time.monotonic() + timeout
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.005)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._disabled or time.monotonic() < self._backoff_until:
                continue
            try:
                if not self._dir_ready:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    self._dir_ready = True
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(item)
                self._consecutive_errors = 0
            except OSError as exc:
                self._consecutive_errors += 1
                if self._consecutive_errors == 1:
                    LOGGER.warning(
                        "Observability JSONL write failed on %s: %s (backing off)",
                        self._path,
                        exc,
                    )
                if self._consecutive_errors >= 3:
                    self._disabled = True
                else:
                    self._backoff_until = time.monotonic() + (2.0 * self._consecutive_errors)


class EventBus:
    """Non-blocking bounded event ring buffer, session store, SSE fan-out, and optional JSONL sink."""

    def __init__(
        self,
        *,
        max_events: int = 500,
        max_sessions: int = 50,
        subscriber_queue_size: int = 64,
        max_subscribers: int = 16,
        event_log_path: str = "",
    ) -> None:
        self._events: deque[ObservabilityEvent] = deque(maxlen=max(1, int(max_events)))
        self._sessions: dict[str, SessionSummary] = {}
        self._max_sessions = max(1, int(max_sessions))
        self._subscriber_queue_size = max(1, int(subscriber_queue_size))
        self.max_subscribers = max(1, int(max_subscribers))
        self._subscribers: list[_Subscriber] = []
        self._sinks: list[Callable[[ObservabilityEvent], None]] = []
        self._sinks_lock = threading.Lock()
        self._seq: int = 0
        self.dropped_count: int = 0
        self._writer: _AsyncJsonlWriter | None = (
            _AsyncJsonlWriter(Path(event_log_path.strip())) if event_log_path.strip() else None
        )

    def add_sink(self, callback: Callable[[ObservabilityEvent], None]) -> None:
        """Register a thread-safe, non-blocking event sink invoked on every emit()."""
        with self._sinks_lock:
            if callback not in self._sinks:
                self._sinks.append(callback)

    def remove_sink(self, callback: Callable[[ObservabilityEvent], None]) -> None:
        """Unregister a previously added event sink (no-op if absent)."""
        with self._sinks_lock:
            self._sinks = [sink for sink in self._sinks if sink is not callback]

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def has_subscriber_capacity(self) -> bool:
        return len(self._subscribers) < self.max_subscribers

    def flush_log(self, *, timeout: float = 0.5) -> None:
        if self._writer is not None:
            self._writer.flush(timeout=timeout)

    def emit(
        self,
        event_type: str,
        *,
        session_id: str | None = None,
        turn_id: int | None = None,
        zone_id: str | None = None,
        correlation_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> ObservabilityEvent:
        self._seq += 1
        event = ObservabilityEvent(
            seq=self._seq,
            ts_utc=_utc_now_iso(),
            correlation_id=correlation_id or session_id or f"evt-{uuid.uuid4().hex[:8]}",
            session_id=session_id,
            turn_id=turn_id,
            zone_id=zone_id,
            event_type=str(event_type).replace("\r", "").replace("\n", ""),
            data=_sanitize_data(data),
        )
        self._events.append(event)
        if self._writer is not None:
            line = json.dumps(event.to_dict(), separators=(",", ":"), default=str) + "\n"
            self._writer.enqueue(line)

        for sub in list(self._subscribers):
            if not event.matches(session_id=sub.session_id, zone_id=sub.zone_id):
                continue
            if sub.queue.full():
                try:
                    sub.queue.get_nowait()
                    self.dropped_count += 1
                except asyncio.QueueEmpty:
                    pass
            try:
                sub.queue.put_nowait(event)
            except asyncio.QueueFull:
                self.dropped_count += 1

        with self._sinks_lock:
            sinks = list(self._sinks)
        for sink in sinks:
            try:
                sink(event)
            except Exception:
                LOGGER.warning(
                    "EventBus sink %r raised on %s", sink, event.event_type, exc_info=True
                )
        return event

    def record_session_started(
        self,
        *,
        session_id: str,
        zone_id: str,
        trigger_reason: str,
    ) -> None:
        self._sessions.pop(session_id, None)
        self._sessions[session_id] = SessionSummary(
            session_id=session_id,
            zone_id=zone_id,
            trigger_reason=trigger_reason,
            started_at_utc=_utc_now_iso(),
        )
        while len(self._sessions) > self._max_sessions:
            oldest = next(iter(self._sessions))
            del self._sessions[oldest]

    def record_turn_completed(
        self,
        *,
        session_id: str,
        first_audio_seconds: float | None = None,
    ) -> None:
        summary = self._sessions.get(session_id)
        if summary is None:
            return
        summary.turn_count += 1
        if first_audio_seconds is not None and first_audio_seconds > 0.0:
            summary.last_first_audio_ms = round(first_audio_seconds * 1000.0, 1)

    def record_session_notified(self, *, session_id: str) -> None:
        summary = self._sessions.get(session_id)
        if summary is not None:
            summary.notified = True

    def record_barge_in(self, *, session_id: str) -> None:
        summary = self._sessions.get(session_id)
        if summary is not None:
            summary.barge_in_count += 1

    def record_session_ended(self, *, session_id: str, reason: str) -> None:
        summary = self._sessions.get(session_id)
        if summary is None:
            return
        summary.ended_at_utc = _utc_now_iso()
        summary.end_reason = reason

    def recent_events(
        self,
        *,
        session_id: str | None = None,
        zone_id: str | None = None,
        limit: int = 20,
    ) -> list[ObservabilityEvent]:
        if limit <= 0:
            return []
        matching = [ev for ev in self._events if ev.matches(session_id=session_id, zone_id=zone_id)]
        return matching[-limit:]

    def recent_sessions(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in reversed(list(self._sessions.values()))]

    def subscribe(
        self,
        *,
        session_id: str | None = None,
        zone_id: str | None = None,
        replay: int = 20,
    ) -> tuple[asyncio.Queue[ObservabilityEvent], list[ObservabilityEvent]]:
        if len(self._subscribers) >= self.max_subscribers:
            raise SubscriberLimitError(f"Maximum SSE subscribers ({self.max_subscribers}) reached")
        q: asyncio.Queue[ObservabilityEvent] = asyncio.Queue(maxsize=self._subscriber_queue_size)
        self._subscribers.append(_Subscriber(queue=q, session_id=session_id, zone_id=zone_id))
        history = self.recent_events(session_id=session_id, zone_id=zone_id, limit=replay)
        return q, history

    def unsubscribe(self, queue: asyncio.Queue[ObservabilityEvent]) -> None:
        self._subscribers = [sub for sub in self._subscribers if sub.queue is not queue]
