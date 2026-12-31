"""MQTT publisher sink translating EventBus lifecycle events to MQTT topics."""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from .observability import ObservabilityEvent, _sanitize_data

LOGGER = logging.getLogger(__name__)

CRITICAL_QOS1_EVENTS: frozenset[str] = frozenset(
    {
        "session_started",
        "session_ended",
        "notification_dispatched",
        "announce_executed",
        "owner_utterance_completed",
        "door_opened",
        "person_departed",
        "zone_preempted",
    }
)

FREE_TEXT_KEYS: frozenset[str] = frozenset(
    {
        "transcript",
        "reply_text",
        "user_text",
        "assistant_text",
        "visual_summary",
        "utterance",
        "message",
        "text",
        "prompt",
        "visitor_name",
        "affiliation",
        "purpose",
        "announcement",
    }
)


class MqttPublisherProtocol(Protocol):
    """Minimal publish interface satisfied by FrigateMqttListener."""

    def publish(self, topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> bool: ...


def _strip_free_text(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_free_text(v)
            for k, v in value.items()
            if str(k).lower() not in FREE_TEXT_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_strip_free_text(item) for item in value]
    return value


def _sanitize_topic_segment(raw: str) -> str:
    return (
        str(raw)
        .strip()
        .replace("/", "_")
        .replace("+", "_")
        .replace("#", "_")
        .replace("\r", "")
        .replace("\n", "")
    )


def _sanitize_topic_prefix(raw: str) -> str:
    segments = [
        _sanitize_topic_segment(part) for part in str(raw).strip().split("/") if part.strip()
    ]
    return "/".join(seg for seg in segments if seg)


def build_mqtt_payload(event: ObservabilityEvent, *, include_text: bool) -> dict[str, Any]:
    """Build a fresh, scrubbed MQTT JSON dict without mutating the source event."""
    envelope = event.to_dict()
    raw_data = envelope.get("data")
    sanitized_data = _sanitize_data(raw_data if isinstance(raw_data, dict) else {})
    if not include_text:
        sanitized_data = _strip_free_text(sanitized_data)
    envelope["data"] = sanitized_data
    return envelope


class MqttEventPublisher:
    """EventBus sink that publishes sanitized lifecycle events to MQTT."""

    def __init__(
        self,
        *,
        publisher: MqttPublisherProtocol,
        topic_prefix: str = "home_voice_agent/events",
        include_text: bool = False,
    ) -> None:
        self._publisher = publisher
        self.topic_prefix = _sanitize_topic_prefix(topic_prefix)
        self.include_text = bool(include_text)

    def handle_event(self, event: ObservabilityEvent) -> None:
        if not self.topic_prefix:
            return
        event_segment = _sanitize_topic_segment(event.event_type)
        if not event_segment or event_segment == "latest":
            return
        payload_dict = build_mqtt_payload(event, include_text=self.include_text)
        payload_json = json.dumps(payload_dict, separators=(",", ":"), default=str)
        is_critical = event.event_type in CRITICAL_QOS1_EVENTS
        qos = 1 if is_critical else 0
        try:
            self._publisher.publish(
                f"{self.topic_prefix}/{event_segment}",
                payload_json,
                retain=False,
                qos=qos,
            )
            if is_critical:
                self._publisher.publish(
                    f"{self.topic_prefix}/latest",
                    payload_json,
                    retain=True,
                    qos=1,
                )
        except Exception as exc:
            LOGGER.debug("Failed to publish MQTT event %s: %s", event_segment, exc)
