from __future__ import annotations

import json
import sys
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import uvicorn
from pydantic import ValidationError

from .prompts import load_prompt_catalog
from .settings import Settings
from .zones import load_zones_config


def _redact_url(raw_url: str) -> str:
    clean = raw_url.strip()
    if not clean:
        return ""
    parsed = urlsplit(clean)
    if not parsed.scheme or not parsed.netloc:
        return "<redacted>" if "@" in clean else clean
    if parsed.username is not None or parsed.password is not None:
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        netloc = f"***:***@{host}{port}"
    else:
        netloc = parsed.netloc
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()))
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) if parts else "Configuration validation failed"


def build_redacted_config_summary(cfg: Settings) -> dict[str, Any]:
    """Validate overlay, zones, and prompts and return a redacted JSON-serializable summary."""
    if cfg.overlay_dir is not None and not cfg.overlay_dir.expanduser().is_dir():
        raise ValueError(f"VOICE_AGENT_OVERLAY_DIR directory does not exist: {cfg.overlay_dir}")

    zones = load_zones_config(cfg)
    catalog = load_prompt_catalog(settings=cfg)
    if not catalog.system_prompt_template:
        raise ValueError("Prompt catalog system prompt template is empty")
    if not catalog.greeting_default:
        raise ValueError("Prompt catalog greeting_default is empty")

    return {
        "ok": True,
        "passive_mode": cfg.passive_mode,
        "listen_host": cfg.listen_host,
        "listen_port": cfg.listen_port,
        "inference_backend": cfg.inference_backend,
        "home_platform": cfg.home_platform,
        "media_transport": cfg.media_transport,
        "overlay_dir": str(cfg.overlay_dir) if cfg.overlay_dir is not None else None,
        "zones_config_path": (
            str(cfg.zones_config_path) if cfg.zones_config_path is not None else None
        ),
        "prompts_dir": str(cfg.prompts_dir),
        "local_prompts_dir": (
            str(cfg.local_prompts_dir) if cfg.local_prompts_dir is not None else None
        ),
        "urls": {
            "go2rtc_base_url": _redact_url(cfg.go2rtc_base_url),
            "go2rtc_rtsp_url": _redact_url(cfg.go2rtc_rtsp_url),
            "audio_input_url": _redact_url(cfg.audio_input_url),
            "snapshot_url": _redact_url(cfg.snapshot_url),
            "media_talk_webhook_url": _redact_url(cfg.media_talk_webhook_url),
            "ha_base_url": _redact_url(cfg.ha_base_url),
            "loom_speech_url": _redact_url(cfg.loom_speech_url),
            "loom_llm_url": _redact_url(cfg.loom_llm_url),
            "loom_tts_url": _redact_url(cfg.loom_tts_url),
            "rocm_speech_url": _redact_url(cfg.rocm_speech_url),
            "rocm_llm_url": _redact_url(cfg.rocm_llm_url),
            "stt_url": _redact_url(cfg.stt_url),
            "llm_url": _redact_url(cfg.llm_url),
            "tts_url": _redact_url(cfg.tts_url),
            "webhook_url": _redact_url(cfg.webhook_url),
        },
        "secrets_configured": {
            "ha_token": cfg.ha_token is not None,
            "frigate_mqtt_password": cfg.frigate_mqtt_password is not None,
            "event_api_token": cfg.event_api_token is not None,
            "inference_api_key": cfg.inference_api_key is not None,
            "webhook_token": cfg.webhook_token is not None,
            "onvif_password": cfg.onvif_password is not None,
            "snapshot_auth_token": cfg.snapshot_auth_token is not None,
            "media_talk_webhook_token": cfg.media_talk_webhook_token is not None,
        },
        "zones": [
            {
                "zone_id": z.zone_id,
                "capabilities": sorted(z.capabilities),
                "media_transport": z.media_transport or cfg.media_transport,
                "has_tts_voice_override": z.tts_voice is not None,
                "has_tts_instructions_override": z.tts_instructions is not None,
                "tts_atempo": z.tts_atempo,
                "tts_supports_instructions": z.tts_supports_instructions,
            }
            for z in zones
        ],
        "prompts": {
            "personal_fragments_count": len(catalog.personal_prompt_fragments),
            "announce_tones": sorted(catalog.announce_tone_instructions.keys()),
            "signal_prefix_configured": bool(catalog.signal_prefix),
        },
    }


def run_config_check() -> int:
    try:
        cfg = Settings()
        summary = build_redacted_config_summary(cfg)
    except ValidationError as exc:
        print(
            json.dumps({"ok": False, "error": _format_validation_error(exc)}, indent=2),
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> None:
    """Start the local FastAPI / WebSocket / WebRTC concierge server or run config-check."""
    args = sys.argv[1:] if argv is None else argv
    if args == ["config-check"]:
        raise SystemExit(run_config_check())
    if args:
        print(
            "Usage: home-voice-agent [config-check]",
            file=sys.stderr,
        )
        raise SystemExit(2)
    cfg = Settings()
    uvicorn.run(
        "home_voice_agent.main:app",
        host=cfg.listen_host,
        port=cfg.listen_port,
    )


if __name__ == "__main__":
    main()
