"""Declarative voice-agent stack profile registry and capability metadata.

Allows switching cleanly between local inference stacks (cascaded Loom, audio-native
Loom, Qwen3-Omni, Haru-4B full-duplex realtime, ROCm reference, OpenAI-compat)
without hand-editing scattered settings or leaking private host/voice values into
the public repository.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from .settings import Settings

STACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

FORBIDDEN_STACK_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "ha_token",
        "mqtt_password",
        "frigate_mqtt_password",
        "event_api_token",
        "inference_api_key",
        "webhook_token",
        "onvif_password",
        "snapshot_auth_token",
        "media_talk_webhook_token",
    }
)

InferenceBackendKind = Literal["loom", "loom_omni", "loom_realtime", "openai_compat", "rocm"]


def _resolve_default_stacks_dir() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "stacks"
    if repo_candidate.is_dir():
        return repo_candidate
    container_candidate = Path("/app/stacks")
    if container_candidate.is_dir():
        return container_candidate
    return Path.cwd() / "stacks"


DEFAULT_STACKS_DIR = _resolve_default_stacks_dir()


class StackCapabilities(BaseModel):
    """Declared pipeline capabilities of a voice-agent inference stack."""

    audio_input: bool = False
    native_audio_output: bool = False
    full_duplex_ws: bool = False
    vision: bool = True
    native_tools: bool = True
    parallel_stt_audit: bool = True
    custom_voice_tts: bool = True


class StackProfileSpec(BaseModel):
    """Declarative, non-secret specification of a named inference stack."""

    stack_id: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=120)
    description: str = ""
    inference_backend: InferenceBackendKind = "loom"
    maturity: Literal["production", "benchmark", "experimental", "generic"] = "production"
    estimated_gtt_gb: float = Field(default=8.0, ge=0.0, le=128.0)
    capabilities: StackCapabilities = Field(default_factory=StackCapabilities)
    defaults: dict[str, Any] = Field(default_factory=dict)


class ResolvedStackSummary(BaseModel):
    """Public, URL- and secret-free runtime summary of the active stack."""

    stack_profile: str
    display_name: str
    inference_backend: str
    maturity: str
    estimated_gtt_gb: float
    capabilities: StackCapabilities
    available_stacks: list[str]


def _validate_no_secret_keys(mapping: dict[str, Any], source_label: str) -> None:
    forbidden = [str(k) for k in mapping if str(k).strip().lower() in FORBIDDEN_STACK_SECRET_KEYS]
    if forbidden:
        joined = ", ".join(sorted(forbidden))
        raise ValueError(
            f"Secret key(s) are forbidden in {source_label}: {joined}. "
            "Supply secrets via environment variables or a secret .env file instead."
        )


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Stack file {path} must be a YAML mapping")
    return {str(k): v for k, v in raw.items()}


def _load_single_stack_file(path: Path, expected_id: str | None = None) -> StackProfileSpec:
    raw = _read_yaml_mapping(path)
    _validate_no_secret_keys(raw, str(path))
    defaults = raw.get("defaults")
    if isinstance(defaults, dict):
        _validate_no_secret_keys(defaults, f"{path}#defaults")
    elif defaults is not None:
        raise ValueError(f"{path}: 'defaults' must be a YAML mapping")

    stack_id = str(raw.get("stack_id") or path.stem).strip()
    if not STACK_ID_RE.fullmatch(stack_id):
        raise ValueError(f"Invalid stack_id {stack_id!r} in {path}")
    if expected_id is not None and stack_id != expected_id:
        raise ValueError(
            f"Stack file {path} declares stack_id={stack_id!r}, expected {expected_id!r}"
        )
    raw["stack_id"] = stack_id
    return StackProfileSpec.model_validate(raw)


def _merge_stack_specs(
    base: StackProfileSpec, overlay_raw: dict[str, Any], source_label: str
) -> StackProfileSpec:
    _validate_no_secret_keys(overlay_raw, source_label)
    merged = base.model_dump()
    overlay_defaults = overlay_raw.get("defaults")
    if isinstance(overlay_defaults, dict):
        _validate_no_secret_keys(overlay_defaults, f"{source_label}#defaults")
        merged_defaults = dict(base.defaults)
        merged_defaults.update(overlay_defaults)
        merged["defaults"] = merged_defaults
    elif overlay_defaults is not None:
        raise ValueError(f"{source_label}: 'defaults' must be a YAML mapping")

    overlay_caps = overlay_raw.get("capabilities")
    if isinstance(overlay_caps, dict):
        merged_caps = dict(merged["capabilities"])
        merged_caps.update(overlay_caps)
        merged["capabilities"] = merged_caps

    for field in (
        "display_name",
        "description",
        "inference_backend",
        "maturity",
        "estimated_gtt_gb",
    ):
        if field in overlay_raw and overlay_raw[field] is not None:
            merged[field] = overlay_raw[field]
    return StackProfileSpec.model_validate(merged)


def list_stack_ids(
    *,
    overlay_dir: Path | None = None,
    stacks_dir: Path | None = None,
) -> list[str]:
    """Return sorted stack profile IDs from built-in stacks/ plus optional overlay stacks/."""
    found: set[str] = set()
    builtin_dir = stacks_dir or DEFAULT_STACKS_DIR
    if builtin_dir.is_dir():
        for path in builtin_dir.glob("*.yaml"):
            if STACK_ID_RE.fullmatch(path.stem):
                found.add(path.stem)
    if overlay_dir is not None:
        ov_stacks = overlay_dir.expanduser() / "stacks"
        if ov_stacks.is_dir():
            for path in ov_stacks.glob("*.yaml"):
                if STACK_ID_RE.fullmatch(path.stem):
                    found.add(path.stem)
    return sorted(found)


def load_stack_profile(
    stack_id: str,
    *,
    overlay_dir: Path | None = None,
    stacks_dir: Path | None = None,
) -> StackProfileSpec:
    """Load a named stack profile, merging optional <overlay_dir>/stacks/<id>.yaml overrides."""
    clean_id = (stack_id or "").strip()
    if not STACK_ID_RE.fullmatch(clean_id):
        raise ValueError(f"Invalid stack_profile {stack_id!r}")

    builtin_dir = stacks_dir or DEFAULT_STACKS_DIR
    builtin_path = builtin_dir / f"{clean_id}.yaml"
    overlay_path = (
        overlay_dir.expanduser() / "stacks" / f"{clean_id}.yaml"
        if overlay_dir is not None
        else None
    )

    spec: StackProfileSpec | None = None
    if builtin_path.is_file():
        spec = _load_single_stack_file(builtin_path, expected_id=clean_id)

    if overlay_path is not None and overlay_path.is_file():
        if spec is None:
            spec = _load_single_stack_file(overlay_path, expected_id=clean_id)
        else:
            raw_ov = _read_yaml_mapping(overlay_path)
            spec = _merge_stack_specs(spec, raw_ov, str(overlay_path))

    if spec is None:
        available = ", ".join(list_stack_ids(overlay_dir=overlay_dir, stacks_dir=stacks_dir))
        raise ValueError(
            f"Unknown stack_profile {clean_id!r}. Available stacks: {available or '(none)'}"
        )
    return spec


def list_stack_profiles(
    *,
    overlay_dir: Path | None = None,
    stacks_dir: Path | None = None,
) -> list[StackProfileSpec]:
    """Load and return all available stack profiles sorted by stack_id."""
    return [
        load_stack_profile(sid, overlay_dir=overlay_dir, stacks_dir=stacks_dir)
        for sid in list_stack_ids(overlay_dir=overlay_dir, stacks_dir=stacks_dir)
    ]


def infer_effective_stack_id(settings: Settings) -> str:
    """Return explicit stack_profile if configured, otherwise infer the closest canonical ID."""
    explicit = settings.stack_profile.strip()
    if explicit:
        return explicit
    if settings.inference_backend == "rocm":
        return "rocm-reference"
    if settings.inference_backend == "openai_compat":
        return "openai-compat"
    if settings.inference_backend == "loom_omni":
        return (
            "loom-qwen3-omni-native"
            if settings.loom_omni_audio_output_enabled
            else "loom-qwen3-omni-hybrid"
        )
    if settings.inference_backend == "loom_realtime":
        return "loom-haru4b-duplex"
    return "loom-gemma4-audio" if settings.loom_audio_input_enabled else "loom-gemma4-cascaded"


def resolve_stack_summary(
    settings: Settings,
    *,
    stacks_dir: Path | None = None,
) -> ResolvedStackSummary:
    """Build a public, URL- and secret-free summary of the active stack configuration."""
    effective_id = infer_effective_stack_id(settings)
    available = list_stack_ids(overlay_dir=settings.overlay_dir, stacks_dir=stacks_dir)
    try:
        spec = load_stack_profile(
            effective_id,
            overlay_dir=settings.overlay_dir,
            stacks_dir=stacks_dir,
        )
    except ValueError:
        spec = StackProfileSpec(
            stack_id=effective_id,
            display_name=effective_id,
            inference_backend=settings.inference_backend,
            maturity="generic",
            estimated_gtt_gb=0.0,
            capabilities=StackCapabilities(
                audio_input=settings.loom_audio_input_enabled,
                native_audio_output=(
                    settings.inference_backend == "loom_omni"
                    and settings.loom_omni_audio_output_enabled
                )
                or settings.inference_backend == "loom_realtime",
                full_duplex_ws=settings.inference_backend == "loom_realtime",
            ),
        )

    # Reflect effective runtime toggles (e.g. env overrides) accurately in capabilities.
    caps = spec.capabilities.model_copy()
    if settings.inference_backend == "loom":
        caps.audio_input = bool(settings.loom_audio_input_enabled)
    elif settings.inference_backend == "loom_omni":
        caps.native_audio_output = bool(settings.loom_omni_audio_output_enabled)
        caps.custom_voice_tts = not bool(settings.loom_omni_audio_output_enabled)

    return ResolvedStackSummary(
        stack_profile=spec.stack_id,
        display_name=spec.display_name,
        inference_backend=settings.inference_backend,
        maturity=spec.maturity,
        estimated_gtt_gb=spec.estimated_gtt_gb,
        capabilities=caps,
        available_stacks=available,
    )
