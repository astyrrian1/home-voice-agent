from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .loom_engine import LoomSessionContext
    from .settings import Settings


def _resolve_default_prompts_dir() -> Path:
    env_dir = os.environ.get("PROMPTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    repo_candidate = Path(__file__).resolve().parents[2] / "prompts"
    if repo_candidate.is_dir():
        return repo_candidate
    container_candidate = Path("/app/prompts")
    if container_candidate.is_dir():
        return container_candidate
    return Path.cwd() / "prompts"


def _resolve_default_local_prompts_dir(prompts_dir: Path) -> Path:
    env_local = os.environ.get("LOCAL_PROMPTS_DIR", "").strip()
    if env_local:
        return Path(env_local)
    return prompts_dir / "local"


DEFAULT_PROMPTS_DIR = _resolve_default_prompts_dir()

CONCIERGE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "notify_occupants",
            "description": (
                "Alert the household once you know why the visitor is at the front door "
                "(skip for unsolicited door-to-door sales, canvassers, or fundraisers)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "visitor_name": {"type": "string"},
                    "affiliation": {"type": "string"},
                    "purpose": {"type": "string"},
                    "announcement": {
                        "type": "string",
                        "description": "Optional short indoor announcement; omit to auto-format.",
                    },
                    "urgent": {
                        "type": "boolean",
                        "description": (
                            "Always set true for any threat, hostile behavior, suspicious activity/prowler, fire/smoke, "
                            "gas or water leak/burst pipe/flooding, medical emergency, property damage (e.g., fallen tree), "
                            "or loose/escaped pet so the household is alerted urgently and no casual small talk follows; "
                            "otherwise omit or set false."
                        ),
                    },
                },
                "required": ["purpose"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "end_session",
            "description": (
                "End the doorbell conversation politely whenever the visit concludes (routine package drop-off "
                "unless a signature or hand-off is requested, goodbye, wrong address, or declined solicitor)."
            ),
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stay_silent",
            "description": "Choose not to speak on this event and continue listening (or close silently alongside end_session).",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    },
]


class _SafeFormatDict(dict[str, object]):
    """Leave unknown {braces} untouched so literal examples in prompt files never raise KeyError."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@dataclass(frozen=True)
class PromptCatalog:
    system_prompt_template: str
    personal_prompt_fragments: tuple[str, ...]
    vision_prefill_with_image: str
    vision_prefill_no_image: str
    greeting_default: str
    tts_style: str
    owner_action_utterances: dict[str, str]
    post_notify_tool_note: str
    standby_checkin_cue: str
    timeout_goodbye_cue: str
    door_open_goodbye_cue: str = ""
    doorbell_rang_title: str = "Front Door — Doorbell Rang"
    doorbell_rang_body: str = "Someone rang the doorbell. Greeting them now."
    visitor_detected_title: str = "Front Door — Visitor at Door"
    visitor_detected_body: str = "Someone is at the front door. Greeting them now."
    summary_title: str = "Front Door Concierge"
    live_reply_title: str = "Front Door Concierge — Live Reply"
    ended_title: str = "Front Door Concierge (Ended)"
    signal_prefix: str = "[Front Door]"
    announce_tone_instructions: dict[str, str] = field(default_factory=dict)

    def render_system_prompt(self, *, door_state: str) -> str:
        sections = [self.system_prompt_template, *self.personal_prompt_fragments]
        combined = "\n\n".join(part for part in sections if part.strip())
        rendered = combined.format_map(_SafeFormatDict(door_state=door_state))
        lines = [" ".join(line.split()) for line in rendered.splitlines()]
        return "\n".join(lines).strip()

    def render_timeout_goodbye_cue(self, reason: str) -> str:
        if reason == "front_door_opened" and self.door_open_goodbye_cue:
            return self.door_open_goodbye_cue
        return self.timeout_goodbye_cue.format_map(_SafeFormatDict(reason=reason))


def _collect_local_fragments(local_dir: Path) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Read sorted *.md prompt fragments and optional utterances.toml from gitignored local dir."""
    if not local_dir.is_dir():
        return (), {}
    fragments: list[str] = []
    for md_path in sorted(local_dir.glob("*.md")):
        if md_path.name.startswith("."):
            continue
        text = md_path.read_text(encoding="utf-8").strip()
        if text:
            fragments.append(text)
    local_toml_path = local_dir / "utterances.toml"
    local_toml: dict[str, Any] = {}
    if local_toml_path.is_file():
        local_toml = tomllib.loads(local_toml_path.read_text(encoding="utf-8"))
    return tuple(fragments), local_toml


@lru_cache(maxsize=16)
def _load_cached_catalog(
    prompts_dir_str: str,
    local_prompts_dir_str: str,
    system_prompt_override_str: str,
) -> PromptCatalog:
    prompts_dir = Path(prompts_dir_str)
    local_dir = Path(local_prompts_dir_str) if local_prompts_dir_str else (prompts_dir / "local")
    sys_path = (
        Path(system_prompt_override_str)
        if system_prompt_override_str
        else (prompts_dir / "concierge_system.md")
    )
    vision_path = prompts_dir / "vision_prefill.md"
    utterances_path = prompts_dir / "utterances.toml"

    system_template = sys_path.read_text(encoding="utf-8").strip()
    vision_template = vision_path.read_text(encoding="utf-8").strip()
    base_toml = tomllib.loads(utterances_path.read_text(encoding="utf-8"))
    personal_fragments, local_toml = _collect_local_fragments(local_dir)

    concierge_cfg = {**(base_toml.get("concierge") or {}), **(local_toml.get("concierge") or {})}
    owner_cfg = {
        **(base_toml.get("owner_actions") or {}),
        **(local_toml.get("owner_actions") or {}),
    }
    cues_cfg = {
        **(base_toml.get("agent_cues") or {}),
        **(local_toml.get("agent_cues") or {}),
    }
    notifications_cfg = {
        **(base_toml.get("notifications") or {}),
        **(local_toml.get("notifications") or {}),
    }
    raw_tones_cfg = {
        **(base_toml.get("announce_tones") or {}),
        **(local_toml.get("announce_tones") or {}),
    }
    announce_tone_instructions = {
        str(k).strip().lower(): str(v).strip()
        for k, v in raw_tones_cfg.items()
        if str(k).strip() and str(v).strip()
    }
    raw_signal_prefix = notifications_cfg.get("signal_prefix")
    signal_prefix = "[Front Door]" if raw_signal_prefix is None else str(raw_signal_prefix).strip()

    return PromptCatalog(
        system_prompt_template=system_template,
        personal_prompt_fragments=personal_fragments,
        vision_prefill_with_image=vision_template,
        vision_prefill_no_image=str(concierge_cfg.get("vision_prefill_no_image") or "").strip(),
        greeting_default=str(concierge_cfg.get("greeting_default") or "").strip(),
        tts_style=str(concierge_cfg.get("tts_style") or "").strip(),
        owner_action_utterances={str(k): str(v) for k, v in owner_cfg.items()},
        post_notify_tool_note=str(cues_cfg.get("post_notify_tool_note") or "").strip(),
        standby_checkin_cue=str(cues_cfg.get("standby_checkin_cue") or "").strip(),
        timeout_goodbye_cue=str(cues_cfg.get("timeout_goodbye_cue") or "").strip(),
        door_open_goodbye_cue=str(cues_cfg.get("door_open_goodbye_cue") or "").strip(),
        doorbell_rang_title=str(
            notifications_cfg.get("doorbell_rang_title") or "Front Door — Doorbell Rang"
        ).strip(),
        doorbell_rang_body=str(
            notifications_cfg.get("doorbell_rang_body")
            or "Someone rang the doorbell. Greeting them now."
        ).strip(),
        visitor_detected_title=str(
            notifications_cfg.get("visitor_detected_title") or "Front Door — Visitor at Door"
        ).strip(),
        visitor_detected_body=str(
            notifications_cfg.get("visitor_detected_body")
            or "Someone is at the front door. Greeting them now."
        ).strip(),
        summary_title=str(notifications_cfg.get("summary_title") or "Front Door Concierge").strip(),
        live_reply_title=str(
            notifications_cfg.get("live_reply_title") or "Front Door Concierge — Live Reply"
        ).strip(),
        ended_title=str(
            notifications_cfg.get("ended_title") or "Front Door Concierge (Ended)"
        ).strip(),
        signal_prefix=signal_prefix,
        announce_tone_instructions=announce_tone_instructions,
    )


def clear_prompt_catalog_cache() -> None:
    _load_cached_catalog.cache_clear()


def load_prompt_catalog(
    *,
    prompts_dir: Path | None = None,
    local_prompts_dir: Path | None = None,
    system_prompt_path: Path | None = None,
    settings: Settings | None = None,
) -> PromptCatalog:
    resolved_dir = Path(
        prompts_dir
        or (getattr(settings, "prompts_dir", None) if settings is not None else None)
        or _resolve_default_prompts_dir()
    ).resolve()
    resolved_local = Path(
        local_prompts_dir
        or (getattr(settings, "local_prompts_dir", None) if settings is not None else None)
        or _resolve_default_local_prompts_dir(resolved_dir)
    ).resolve()
    resolved_sys = system_prompt_path or (
        getattr(settings, "system_prompt_path", None) if settings is not None else None
    )
    return _load_cached_catalog(
        str(resolved_dir),
        str(resolved_local),
        str(Path(resolved_sys).resolve()) if resolved_sys is not None else "",
    )


def build_system_prompt(
    ctx: LoomSessionContext,
    *,
    settings: Settings | None = None,
) -> str:
    catalog = load_prompt_catalog(settings=settings)
    base = catalog.render_system_prompt(door_state=ctx.door_state)
    overlay = (getattr(ctx, "prompt_overlay_text", "") or "").strip()
    if overlay:
        return f"{base}\n\n{overlay}"
    return base
