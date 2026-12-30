#!/usr/bin/env python3
"""Zero-dependency CLI watching home-voice-agent over its public HTTP/SSE API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect recent sessions or tail live SSE events from home-voice-agent."
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8189",
        help="Base URL of home-voice-agent (default: http://127.0.0.1:8189).",
    )
    parser.add_argument(
        "--token-file",
        default="",
        help="Path to a file containing the Bearer EVENT_API_TOKEN (preferred over --token).",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("EVENT_API_TOKEN", ""),
        help=(
            "Bearer EVENT_API_TOKEN (defaults to EVENT_API_TOKEN env var; WARNING: CLI args are "
            "visible in ps process listings — prefer EVENT_API_TOKEN or --token-file)."
        ),
    )
    parser.add_argument(
        "--recent",
        action="store_true",
        help="Fetch and display /v1/sessions/recent instead of streaming SSE events.",
    )
    parser.add_argument("--zone", default="", help="Filter SSE stream by zone_id.")
    parser.add_argument("--session", default="", help="Filter SSE stream by session_id.")
    parser.add_argument(
        "--replay",
        type=int,
        default=20,
        help="Number of recent events to replay on connect (0-200).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit raw JSON / JSONL instead of formatted human text.",
    )
    return parser


def _build_headers(token: str) -> dict[str, str]:
    headers = {"Accept": "text/event-stream, application/json"}
    clean_tok = token.strip()
    if clean_tok:
        headers["Authorization"] = f"Bearer {clean_tok}"
    return headers


def format_event_line(event: dict[str, Any]) -> str:
    seq = event.get("seq", "?")
    ts = str(event.get("ts_utc") or "")
    ev_type = str(event.get("event_type") or "unknown")
    zone = str(event.get("zone_id") or "-")
    session = str(event.get("session_id") or "-")
    turn = event.get("turn_id")
    turn_label = f"t{turn}" if turn is not None else "-"
    data = event.get("data")
    data_str = json.dumps(data, separators=(",", ":")) if isinstance(data, dict) and data else ""
    parts = [f"#{seq}", ts, ev_type, f"zone={zone}", f"session={session}", f"turn={turn_label}"]
    if data_str:
        parts.append(data_str)
    return " | ".join(parts)


def format_recent_sessions(payload: dict[str, Any]) -> str:
    sessions = payload.get("sessions") or []
    active = payload.get("active_session_id") or "none"
    dropped = payload.get("dropped_events", 0)
    lines = [f"active_session={active} dropped_events={dropped} count={len(sessions)}"]
    for item in sessions:
        if not isinstance(item, dict):
            continue
        lines.append(
            f"- {item.get('session_id')} zone={item.get('zone_id')} "
            f"trigger={item.get('trigger_reason')} turns={item.get('turn_count')} "
            f"barge_ins={item.get('barge_in_count')} notified={item.get('notified')} "
            f"end={item.get('end_reason') or 'active'} "
            f"fa_ms={item.get('last_first_audio_ms')}"
        )
    return "\n".join(lines)


def _build_stream_url(base_url: str, *, zone: str, session: str, replay: int) -> str:
    params: dict[str, str] = {"replay": str(max(0, min(200, replay)))}
    if zone.strip():
        params["zone_id"] = zone.strip()
    if session.strip():
        params["session_id"] = session.strip()
    return f"{base_url.rstrip('/')}/v1/events/stream?{urllib.parse.urlencode(params)}"


def _resolve_token(*, token: str, token_file: str) -> str:
    clean_file = token_file.strip()
    if clean_file:
        return Path(clean_file).read_text(encoding="utf-8").strip()
    return token.strip()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        resolved_token = _resolve_token(token=args.token, token_file=args.token_file)
    except OSError as exc:
        print(f"Failed to read --token-file: {exc}", file=sys.stderr)
        return 1
    headers = _build_headers(resolved_token)
    base = args.url.rstrip("/")

    try:
        if args.recent:
            req = urllib.request.Request(f"{base}/v1/sessions/recent", headers=headers)
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if args.json:
                print(json.dumps(payload))
            else:
                print(format_recent_sessions(payload))
            return 0

        stream_url = _build_stream_url(
            base,
            zone=args.zone,
            session=args.session,
            replay=args.replay,
        )
        req = urllib.request.Request(stream_url, headers=headers)
        with urllib.request.urlopen(req, timeout=45.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if args.json:
                    print(json.dumps(event), flush=True)
                else:
                    print(format_event_line(event), flush=True)
        return 0
    except KeyboardInterrupt:
        return 0
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.reason}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Connection error: {exc.reason}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
