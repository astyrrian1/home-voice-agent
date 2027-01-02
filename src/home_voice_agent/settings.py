from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from .prompts import DEFAULT_PROMPTS_DIR, load_prompt_catalog
from .stacks import (
    FORBIDDEN_STACK_SECRET_KEYS,
    InferenceBackendKind,
    load_stack_profile,
)

LOGGER = logging.getLogger(__name__)

_FORBIDDEN_PROFILE_SECRET_KEYS: frozenset[str] = FORBIDDEN_STACK_SECRET_KEYS


def _extract_overlay_dir(data: dict[str, Any]) -> Path | None:
    for key in ("overlay_dir", "VOICE_AGENT_OVERLAY_DIR"):
        raw = data.get(key)
        if isinstance(raw, Path):
            return raw.expanduser()
        if isinstance(raw, str) and raw.strip():
            return Path(raw.strip()).expanduser()
    return None


def _build_alias_to_field(settings_cls: type[BaseSettings]) -> dict[str, str]:
    alias_to_field: dict[str, str] = {}
    for field_name, field_info in settings_cls.model_fields.items():
        alias_to_field[field_name.lower()] = field_name
        val_alias = field_info.validation_alias
        if isinstance(val_alias, str):
            alias_to_field[val_alias.lower()] = field_name
    return alias_to_field


def _map_non_secret_fields(
    raw_doc: dict[str, Any],
    *,
    source_label: str,
    alias_to_field: dict[str, str],
) -> dict[str, Any]:
    forbidden_found: list[str] = []
    for raw_key in raw_doc:
        key_lower = str(raw_key).strip().lower()
        canonical = alias_to_field.get(key_lower, key_lower)
        if key_lower in _FORBIDDEN_PROFILE_SECRET_KEYS or (
            canonical in _FORBIDDEN_PROFILE_SECRET_KEYS
        ):
            forbidden_found.append(str(raw_key))
    if forbidden_found:
        names = ", ".join(sorted(forbidden_found))
        raise ValueError(
            f"Secret key(s) are forbidden in {source_label}: {names}. "
            "Supply secrets via environment variables or a secret .env file instead."
        )

    parsed: dict[str, Any] = {}
    for raw_key, value in raw_doc.items():
        key_lower = str(raw_key).strip().lower()
        mapped_field = alias_to_field.get(key_lower)
        if mapped_field is None or mapped_field == "overlay_dir":
            continue
        parsed[mapped_field] = value
    return parsed


def _load_yaml_settings_file(
    yaml_path: Path,
    settings_cls: type[BaseSettings],
    *,
    alias_to_field: dict[str, str] | None = None,
) -> dict[str, Any]:
    if not yaml_path.is_file():
        return {}
    try:
        raw_doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {yaml_path}: {exc}") from exc
    if raw_doc is None:
        return {}
    if not isinstance(raw_doc, dict):
        raise ValueError(f"Overlay profile {yaml_path} must be a YAML mapping")

    mapping = alias_to_field if alias_to_field is not None else _build_alias_to_field(settings_cls)
    return _map_non_secret_fields(raw_doc, source_label=str(yaml_path), alias_to_field=mapping)


def _load_profile_yaml(overlay_dir: Path, settings_cls: type[BaseSettings]) -> dict[str, Any]:
    return _load_yaml_settings_file(overlay_dir / "profile.yaml", settings_cls)


def _extract_stack_profile(data: dict[str, Any]) -> str:
    for key in ("stack_profile", "STACK_PROFILE"):
        raw = data.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


class _ProfileYamlSettingsSource(PydanticBaseSettingsSource):
    """Load non-secret stack presets and overlay YAML defaults below env/.env.

    Precedence (highest to lowest):
      init kwargs > env vars > .env > active-stack.yaml >
      selected stack preset (when chosen via init/env/.env/active-stack.yaml) >
      overlay profile.yaml > selected stack preset (when chosen inside profile.yaml) >
      Settings field defaults.
    """

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        *,
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
    ) -> None:
        super().__init__(settings_cls)
        self._init_settings = init_settings
        self._env_settings = env_settings
        self._dotenv_settings = dotenv_settings

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        del field, field_name
        return None, "", False

    def __call__(self) -> dict[str, Any]:
        overlay_dir: Path | None = None
        explicit_stack = ""
        for source in (self._init_settings, self._env_settings, self._dotenv_settings):
            values = source()
            if overlay_dir is None:
                overlay_dir = _extract_overlay_dir(values)
            if not explicit_stack:
                explicit_stack = _extract_stack_profile(values)

        alias_to_field = _build_alias_to_field(self.settings_cls)
        profile_data: dict[str, Any] = {}
        active_stack_data: dict[str, Any] = {}
        if overlay_dir is not None:
            resolved_overlay = overlay_dir.expanduser()
            profile_data = _load_yaml_settings_file(
                resolved_overlay / "profile.yaml",
                self.settings_cls,
                alias_to_field=alias_to_field,
            )
            active_stack_data = _load_yaml_settings_file(
                resolved_overlay / "active-stack.yaml",
                self.settings_cls,
                alias_to_field=alias_to_field,
            )

        active_stack_id = str(active_stack_data.get("stack_profile") or "").strip()
        profile_stack_id = str(profile_data.get("stack_profile") or "").strip()

        stack_id = explicit_stack or active_stack_id or profile_stack_id
        stack_overrides_profile = bool(explicit_stack or active_stack_id)

        stack_defaults: dict[str, Any] = {}
        if stack_id:
            spec = load_stack_profile(stack_id, overlay_dir=overlay_dir)
            stack_defaults = _map_non_secret_fields(
                spec.defaults,
                source_label=f"stack:{spec.stack_id}",
                alias_to_field=alias_to_field,
            )
            stack_defaults["stack_profile"] = spec.stack_id

        if stack_overrides_profile:
            return {**profile_data, **stack_defaults, **active_stack_data}
        return {**stack_defaults, **profile_data, **active_stack_data}


def _resolve_default_lock_path() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "locks" / "loom-models.json"
    if repo_candidate.is_file():
        return repo_candidate
    container_candidate = Path("/app/locks/loom-models.json")
    if container_candidate.is_file():
        return container_candidate
    return Path.cwd() / "locks" / "loom-models.json"


def _resolve_default_rocm_lock_path() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "locks" / "rocm-models.json"
    if repo_candidate.is_file():
        return repo_candidate
    container_candidate = Path("/app/locks/rocm-models.json")
    if container_candidate.is_file():
        return container_candidate
    return Path.cwd() / "locks" / "rocm-models.json"


DEFAULT_LOCK_PATH = _resolve_default_lock_path()
DEFAULT_ROCM_LOCK_PATH = _resolve_default_rocm_lock_path()


class Settings(BaseSettings):
    """Strict 100% local Halo AI + Loom doorbell agent configuration."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    passive_mode: bool = Field(default=True, validation_alias="PASSIVE_MODE")
    listen_host: str = Field(default="127.0.0.1", validation_alias="LISTEN_HOST")
    listen_port: int = Field(default=8189, validation_alias="LISTEN_PORT")

    # Declarative stack profile (loads non-secret defaults from stacks/<id>.yaml)
    stack_profile: str = Field(default="", validation_alias="STACK_PROFILE")
    # Externalized prompts & local inference backend
    inference_backend: InferenceBackendKind = Field(
        default="loom", validation_alias="INFERENCE_BACKEND"
    )
    # Generic OpenAI-compatible local inference endpoints (used when INFERENCE_BACKEND=openai_compat)
    stt_url: str = Field(default="http://127.0.0.1:8000", validation_alias="STT_URL")
    stt_model: str = Field(default="whisper-1", validation_alias="STT_MODEL")
    llm_url: str = Field(default="http://127.0.0.1:8001", validation_alias="LLM_URL")
    llm_model: str = Field(default="gemma-4-E4B-it", validation_alias="LLM_MODEL")
    tts_url: str = Field(default="http://127.0.0.1:8002", validation_alias="TTS_URL")
    tts_model: str = Field(default="kokoro", validation_alias="TTS_MODEL")
    tts_voice: str = Field(default="af_heart", validation_alias="TTS_VOICE")
    inference_api_key: SecretStr | None = Field(default=None, validation_alias="INFERENCE_API_KEY")
    overlay_dir: Path | None = Field(default=None, validation_alias="VOICE_AGENT_OVERLAY_DIR")
    prompts_dir: Path = Field(default=DEFAULT_PROMPTS_DIR, validation_alias="PROMPTS_DIR")
    local_prompts_dir: Path | None = Field(default=None, validation_alias="LOCAL_PROMPTS_DIR")
    system_prompt_path: Path | None = Field(default=None, validation_alias="SYSTEM_PROMPT_PATH")
    zones_config_path: Path | None = Field(default=None, validation_alias="ZONES_CONFIG_PATH")
    loom_lock_path: Path = Field(default=DEFAULT_LOCK_PATH, validation_alias="LOOM_LOCK_PATH")
    loom_speech_url: str = Field(
        default="http://127.0.0.1:13320", validation_alias="LOOM_SPEECH_URL"
    )
    loom_llm_url: str = Field(default="http://127.0.0.1:13321", validation_alias="LOOM_LLM_URL")
    loom_llm_model: str = Field(default="", validation_alias="LOOM_LLM_MODEL")
    loom_llm_temperature: float = Field(
        default=0.3, ge=0.0, le=2.0, validation_alias="LOOM_LLM_TEMPERATURE"
    )
    loom_stt_model: str = Field(default="", validation_alias="LOOM_STT_MODEL")
    loom_vision_enabled: bool = Field(default=True, validation_alias="LOOM_VISION_ENABLED")
    loom_tts_url: str = Field(default="", validation_alias="LOOM_TTS_URL")
    loom_tts_model: str = Field(default="", validation_alias="LOOM_TTS_MODEL")
    loom_tts_voice: str = Field(default="aiden", validation_alias="LOOM_TTS_VOICE")
    loom_tts_speed: float = Field(default=1.0, ge=0.5, le=2.0, validation_alias="LOOM_TTS_SPEED")
    loom_tts_atempo: float = Field(
        default=1.0, ge=0.75, le=1.50, validation_alias="LOOM_TTS_ATEMPO"
    )
    loom_tts_instructions: str = Field(default="", validation_alias="LOOM_TTS_INSTRUCTIONS")
    loom_tts_supports_instructions: bool = Field(
        default=True, validation_alias="LOOM_TTS_SUPPORTS_INSTRUCTIONS"
    )
    loom_tts_pronunciations: dict[str, str] = Field(
        default_factory=dict, validation_alias="LOOM_TTS_PRONUNCIATIONS"
    )
    loom_tts_phonetic_replacements: dict[str, str] = Field(
        default_factory=dict, validation_alias="LOOM_TTS_PHONETIC_REPLACEMENTS"
    )
    loom_tts_tone_voices: dict[str, str] = Field(
        default_factory=dict, validation_alias="LOOM_TTS_TONE_VOICES"
    )
    loom_tts_tone_atempo: dict[str, float] = Field(
        default_factory=dict, validation_alias="LOOM_TTS_TONE_ATEMPO"
    )
    loom_vision_max_width: int = Field(
        default=800, ge=0, le=4096, validation_alias="LOOM_VISION_MAX_WIDTH"
    )
    loom_audio_input_enabled: bool = Field(
        default=False, validation_alias="LOOM_AUDIO_INPUT_ENABLED"
    )
    loom_audio_trim_silence: bool = Field(default=True, validation_alias="LOOM_AUDIO_TRIM_SILENCE")
    loom_omni_url: str = Field(default="http://127.0.0.1:13327", validation_alias="LOOM_OMNI_URL")
    loom_omni_model: str = Field(
        default="Qwen/Qwen3-Omni-30B-A3B-Instruct", validation_alias="LOOM_OMNI_MODEL"
    )
    loom_omni_audio_output_enabled: bool = Field(
        default=False, validation_alias="LOOM_OMNI_AUDIO_OUTPUT_ENABLED"
    )
    loom_omni_voice: str = Field(default="chelsie", validation_alias="LOOM_OMNI_VOICE")
    loom_omni_tap_mode: Literal["off", "optional", "required"] = Field(
        default="optional", validation_alias="LOOM_OMNI_TAP_MODE"
    )
    loom_omni_suppress_on_tool_call: bool = Field(
        default=True, validation_alias="LOOM_OMNI_SUPPRESS_ON_TOOL_CALL"
    )
    loom_realtime_url: str = Field(
        default="ws://127.0.0.1:13329/v1/realtime", validation_alias="LOOM_REALTIME_URL"
    )
    loom_realtime_model: str = Field(default="haru-4b-rt", validation_alias="LOOM_REALTIME_MODEL")
    loom_realtime_sidecar_enabled: bool = Field(
        default=True, validation_alias="LOOM_REALTIME_SIDECAR_ENABLED"
    )
    loom_request_timeout_seconds: float = Field(
        default=15.0, validation_alias="LOOM_REQUEST_TIMEOUT_SECONDS"
    )

    # First-class PyTorch ROCm + llama.cpp ROCm backend endpoints on Halo (127.0.0.1)
    rocm_lock_path: Path = Field(default=DEFAULT_ROCM_LOCK_PATH, validation_alias="ROCM_LOCK_PATH")
    rocm_speech_url: str = Field(
        default="http://127.0.0.1:13330", validation_alias="ROCM_SPEECH_URL"
    )
    rocm_llm_url: str = Field(default="http://127.0.0.1:13331", validation_alias="ROCM_LLM_URL")
    rocm_llm_slot_id: int = Field(default=0, ge=-1, le=64, validation_alias="ROCM_LLM_SLOT_ID")
    rocm_llm_aux_slot_id: int = Field(
        default=1, ge=-1, le=64, validation_alias="ROCM_LLM_AUX_SLOT_ID"
    )
    rocm_request_timeout_seconds: float = Field(
        default=20.0, validation_alias="ROCM_REQUEST_TIMEOUT_SECONDS"
    )

    # Native 10 ms WebRTC APM worker (Full-Duplex AEC + Noise Suppression)
    aec_worker_command: str = Field(
        default="/usr/local/bin/doorbell-webrtc-apm-worker --engine native_webrtc_apm --stream-delay-ms {stream_delay_ms}",
        validation_alias="AEC_WORKER_COMMAND",
    )
    aec_stream_delay_ms: int = Field(
        default=160, ge=0, le=500, validation_alias="AEC_STREAM_DELAY_MS"
    )
    aec_render_lead_ms: int = Field(
        default=360, ge=0, le=1500, validation_alias="AEC_RENDER_LEAD_MS"
    )
    post_playback_echo_tail_ms: int = Field(
        default=1350, ge=0, le=2500, validation_alias="POST_PLAYBACK_ECHO_TAIL_MS"
    )
    aec_require_native_engine: bool = Field(
        default=True, validation_alias="AEC_REQUIRE_NATIVE_ENGINE"
    )

    # Media transport backend ("go2rtc", "rtsp_direct", or "null")
    media_transport: Literal["go2rtc", "rtsp_direct", "null"] = Field(
        default="go2rtc", validation_alias="MEDIA_TRANSPORT"
    )
    audio_input_url: str = Field(default="", validation_alias="AUDIO_INPUT_URL")
    snapshot_url: str = Field(default="", validation_alias="SNAPSHOT_URL")
    snapshot_auth_token: SecretStr | None = Field(
        default=None, validation_alias="SNAPSHOT_AUTH_TOKEN"
    )
    media_talk_webhook_url: str = Field(default="", validation_alias="MEDIA_TALK_WEBHOOK_URL")
    media_talk_webhook_token: SecretStr | None = Field(
        default=None, validation_alias="MEDIA_TALK_WEBHOOK_TOKEN"
    )
    media_talk_webhook_timeout_seconds: float = Field(
        default=5.0, gt=0.1, le=30.0, validation_alias="MEDIA_TALK_WEBHOOK_TIMEOUT_SECONDS"
    )

    # go2rtc audio transport (outbound WebRTC /api/webrtc + in-process PyAV; zero ffmpeg, zero inbound WAV)
    go2rtc_base_url: str = Field(
        default="http://192.0.2.20:1984", validation_alias="GO2RTC_BASE_URL"
    )
    go2rtc_rtsp_url: str = Field(
        default="rtsp://192.0.2.20:8554/front_doorbell?audio",
        validation_alias="GO2RTC_RTSP_URL",
    )
    go2rtc_mic_stream: str = Field(default="", validation_alias="GO2RTC_MIC_STREAM")
    go2rtc_snapshot_stream: str = Field(default="", validation_alias="GO2RTC_SNAPSHOT_STREAM")
    go2rtc_talk_stream: str = Field(
        default="front_doorbell_agent_talk",
        validation_alias="GO2RTC_TALK_STREAM",
    )
    output_silence_preroll_seconds: float = Field(
        default=0.14, ge=0.0, le=3.0, validation_alias="OUTPUT_SILENCE_PREROLL_SECONDS"
    )
    output_burst_preroll_frames: int = Field(
        default=6, ge=0, le=30, validation_alias="OUTPUT_BURST_PREROLL_FRAMES"
    )
    tts_vocoder_cushion_scale: float = Field(
        default=1.0, ge=0.0, le=2.0, validation_alias="TTS_VOCODER_CUSHION_SCALE"
    )
    # Local CPU Silero VAD v5 wind gate & acoustic turn-end silence tuning
    silero_vad_enabled: bool = Field(default=True, validation_alias="SILERO_VAD_ENABLED")
    silero_vad_threshold: float = Field(
        default=0.45, ge=0.05, le=0.95, validation_alias="SILERO_VAD_THRESHOLD"
    )
    end_silence_ms: int = Field(default=470, ge=120, le=2500, validation_alias="END_SILENCE_MS")
    barge_in_min_rms: int = Field(
        default=900, ge=100, le=10000, validation_alias="BARGE_IN_MIN_RMS"
    )
    barge_in_onset_confirm_ms: int = Field(
        default=180, ge=40, le=1000, validation_alias="BARGE_IN_ONSET_CONFIRM_MS"
    )
    barge_in_render_echo_rms_ratio: float = Field(
        default=0.22, ge=0.0, le=2.0, validation_alias="BARGE_IN_RENDER_ECHO_RMS_RATIO"
    )
    # Opt-in speculative EOU peek (fail-closed / OFF by default)
    speculative_eou_enabled: bool = Field(default=False, validation_alias="SPECULATIVE_EOU_ENABLED")
    speculative_eou_pause_ms: int = Field(
        default=160, ge=60, le=1000, validation_alias="SPECULATIVE_EOU_PAUSE_MS"
    )
    speculative_eou_min_speech_ms: int = Field(
        default=500, ge=100, le=5000, validation_alias="SPECULATIVE_EOU_MIN_SPEECH_MS"
    )
    speculative_eou_threshold: float = Field(
        default=0.75, ge=0.0, le=1.0, validation_alias="SPECULATIVE_EOU_THRESHOLD"
    )
    # Optional append-only JSONL sink for observability events (empty = memory/SSE only)
    event_log_path: str = Field(default="", validation_alias="EVENT_LOG_PATH")
    # Optional MQTT lifecycle event publishing (reuses FRIGATE_MQTT_* broker connection)
    mqtt_events_enabled: bool = Field(default=False, validation_alias="MQTT_EVENTS_ENABLED")
    mqtt_events_topic_prefix: str = Field(
        default="home_voice_agent/events", validation_alias="MQTT_EVENTS_TOPIC_PREFIX"
    )
    mqtt_events_availability_topic: str = Field(
        default="home_voice_agent/status", validation_alias="MQTT_EVENTS_AVAILABILITY_TOPIC"
    )
    mqtt_events_include_text: bool = Field(
        default=False, validation_alias="MQTT_EVENTS_INCLUDE_TEXT"
    )
    # Privacy: keep raw conversation text out of INFO logs unless explicitly opted in
    log_conversation_text: bool = Field(default=False, validation_alias="LOG_CONVERSATION_TEXT")
    # Vision snapshot settle, width cap, standby age-gated refresh & button-session empty-porch cleanup
    snapshot_max_width: int = Field(
        default=1024, ge=0, le=4096, validation_alias="SNAPSHOT_MAX_WIDTH"
    )
    snapshot_prefer_ha_proxy: bool = Field(
        default=False, validation_alias="SNAPSHOT_PREFER_HA_PROXY"
    )
    snapshot_settle_delay_seconds: float = Field(
        default=0.45, ge=0.0, le=2.0, validation_alias="SNAPSHOT_SETTLE_DELAY_SECONDS"
    )
    snapshot_refresh_min_age_seconds: float = Field(
        default=3.0, ge=0.0, le=60.0, validation_alias="SNAPSHOT_REFRESH_MIN_AGE_SECONDS"
    )
    empty_porch_grace_seconds: float = Field(
        default=6.0, ge=0.5, le=30.0, validation_alias="EMPTY_PORCH_GRACE_SECONDS"
    )
    empty_porch_hard_close_seconds: float = Field(
        default=20.0, ge=0.5, le=120.0, validation_alias="EMPTY_PORCH_HARD_CLOSE_SECONDS"
    )
    silence_tick_seconds: float = Field(
        default=6.0, ge=0.0, le=60.0, validation_alias="SILENCE_TICK_SECONDS"
    )
    max_consecutive_silence_ticks: int = Field(
        default=8, ge=0, le=60, validation_alias="MAX_CONSECUTIVE_SILENCE_TICKS"
    )

    # Home control & notification platform ("homeassistant", "standalone", or "webhook")
    home_platform: Literal["homeassistant", "standalone", "webhook"] = Field(
        default="homeassistant", validation_alias="HOME_PLATFORM"
    )
    webhook_url: str = Field(default="", validation_alias="WEBHOOK_URL")
    webhook_token: SecretStr | None = Field(default=None, validation_alias="WEBHOOK_TOKEN")
    webhook_timeout_seconds: float = Field(
        default=2.0, gt=0.1, le=10.0, validation_alias="WEBHOOK_TIMEOUT_SECONDS"
    )
    event_api_token: SecretStr | None = Field(default=None, validation_alias="EVENT_API_TOKEN")

    # Home Assistant persistent WebSocket & local-only announcements
    ha_base_url: str = Field(default="http://192.0.2.30:8123", validation_alias="HA_BASE_URL")
    ha_token: SecretStr | None = Field(default=None, validation_alias="HA_TOKEN")
    ha_enabled_entity: str = Field(
        default="input_boolean.front_door_doorbell_ai_enabled",
        validation_alias="HA_ENABLED_ENTITY",
    )
    ha_door_sensor_entity: str = Field(
        default="binary_sensor.front_door_contact",
        validation_alias="HA_DOOR_SENSOR_ENTITY",
    )
    ha_zone_home_entity: str = Field(default="zone.home", validation_alias="HA_ZONE_HOME_ENTITY")
    ha_sun_entity: str = Field(default="sun.sun", validation_alias="HA_SUN_ENTITY")
    ha_weather_entity: str = Field(default="", validation_alias="HA_WEATHER_ENTITY")
    ha_context_entity: str = Field(default="", validation_alias="HA_CONTEXT_ENTITY")
    local_timezone: str = Field(default="", validation_alias="LOCAL_TIMEZONE")
    ha_visitor_button_entity: str = Field(
        default="binary_sensor.front_doorbell_visitor",
        validation_alias="HA_VISITOR_BUTTON_ENTITY",
    )
    ha_camera_entity: str = Field(
        default="camera.front_doorbell_mainstream",
        validation_alias="HA_CAMERA_ENTITY",
    )
    ha_notifications_enabled: bool = Field(
        default=True, validation_alias="HA_NOTIFICATIONS_ENABLED"
    )
    ha_mobile_notify_service: str = Field(
        default="notify.mobile_app_primary_phone", validation_alias="HA_MOBILE_NOTIFY_SERVICE"
    )
    ha_signal_notify_service: str = Field(
        default="notify.signal", validation_alias="HA_SIGNAL_NOTIFY_SERVICE"
    )
    ha_notify_timeout_seconds: float = Field(
        default=1.5, gt=0.1, le=5.0, validation_alias="HA_NOTIFY_TIMEOUT_SECONDS"
    )
    ha_announce_timeout_seconds: float = Field(
        default=20.0, gt=0.1, le=30.0, validation_alias="HA_ANNOUNCE_TIMEOUT_SECONDS"
    )
    ha_announce_service: str = Field(
        default="tts.speak",
        validation_alias="HA_ANNOUNCE_SERVICE",
    )
    ha_announce_media_player: str = Field(
        default="media_player.entire_house",
        validation_alias="HA_ANNOUNCE_MEDIA_PLAYER",
    )
    ha_announce_media_player_entity: str = Field(
        default="input_text.house_voice_announce_player",
        validation_alias="HA_ANNOUNCE_MEDIA_PLAYER_ENTITY",
    )
    ha_local_tts_providers: tuple[str, ...] = Field(
        default=("tts.halo_piper_lessac", "tts.halo_qwen3_aiden"),
        validation_alias="HA_LOCAL_TTS_PROVIDERS",
    )

    # Frigate MQTT & ONVIF physical doorbell triggers
    frigate_mqtt_host: str = Field(default="192.0.2.40", validation_alias="FRIGATE_MQTT_HOST")
    frigate_mqtt_port: int = Field(default=1883, validation_alias="FRIGATE_MQTT_PORT")
    frigate_mqtt_username: str = Field(default="", validation_alias="FRIGATE_MQTT_USERNAME")
    frigate_mqtt_password: SecretStr | None = Field(
        default=None, validation_alias="FRIGATE_MQTT_PASSWORD"
    )
    frigate_mqtt_topic: str = Field(default="frigate/events", validation_alias="FRIGATE_MQTT_TOPIC")
    frigate_camera_name: str = Field(
        default="front_doorbell", validation_alias="FRIGATE_CAMERA_NAME"
    )
    frigate_min_person_area: int = Field(default=20000, validation_alias="FRIGATE_MIN_PERSON_AREA")
    frigate_min_person_dwell_seconds: float = Field(
        default=2.5, validation_alias="FRIGATE_MIN_PERSON_DWELL_SECONDS"
    )
    frigate_cooldown_seconds: float = Field(
        default=30.0, validation_alias="FRIGATE_COOLDOWN_SECONDS"
    )

    onvif_enabled: bool = Field(default=False, validation_alias="ONVIF_ENABLED")
    onvif_host: str = Field(default="192.0.2.50", validation_alias="ONVIF_HOST")
    onvif_port: int = Field(default=8000, validation_alias="ONVIF_PORT")
    onvif_username: str = Field(default="admin", validation_alias="ONVIF_USERNAME")
    onvif_password: SecretStr | None = Field(default=None, validation_alias="ONVIF_PASSWORD")

    # Session limits & optional greeting override (residence details live in gitignored prompts/local/)
    max_session_seconds: float = Field(default=0.0, ge=0.0, validation_alias="MAX_SESSION_SECONDS")
    post_notify_idle_timeout_seconds: float = Field(
        default=25.0, ge=0.2, le=120.0, validation_alias="POST_NOTIFY_IDLE_TIMEOUT_SECONDS"
    )
    post_notify_checkin_seconds: float = Field(
        default=8.0, ge=0.0, le=60.0, validation_alias="POST_NOTIFY_CHECKIN_SECONDS"
    )
    door_activity_cooldown_seconds: float = Field(
        default=60.0, ge=0.0, le=600.0, validation_alias="DOOR_ACTIVITY_COOLDOWN_SECONDS"
    )
    door_open_shutdown_deadline_seconds: float = Field(
        default=2.0, gt=0.2, le=2.0, validation_alias="DOOR_OPEN_SHUTDOWN_DEADLINE_SECONDS"
    )
    door_open_winddown_timeout_seconds: float = Field(
        default=4.5, ge=0.0, le=10.0, validation_alias="DOOR_OPEN_WINDDOWN_TIMEOUT_SECONDS"
    )
    greeting_text: str = Field(default="", validation_alias="GREETING_TEXT")
    live_vision_greeting: bool = Field(default=False, validation_alias="LIVE_VISION_GREETING")

    @field_validator("loom_tts_tone_voices", mode="after")
    @classmethod
    def _normalize_tone_voices(cls, value: dict[str, str]) -> dict[str, str]:
        return {
            str(k).strip().lower(): str(v).strip()
            for k, v in value.items()
            if str(k).strip() and str(v).strip()
        }

    @field_validator("loom_tts_tone_atempo", mode="after")
    @classmethod
    def _validate_tone_atempo(cls, value: dict[str, float]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for k, v in value.items():
            clean_key = str(k).strip().lower()
            if not clean_key:
                continue
            atempo = float(v)
            if not (0.75 <= atempo <= 1.50):
                raise ValueError(
                    f"loom_tts_tone_atempo[{clean_key!r}] must be within [0.75, 1.50], got {atempo}"
                )
            normalized[clean_key] = atempo
        return normalized

    @field_validator("home_platform", mode="before")
    @classmethod
    def _normalize_home_platform(cls, value: object) -> object:
        if isinstance(value, str):
            clean = value.strip().lower()
            if clean == "home_assistant":
                return "homeassistant"
            return clean
        return value

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        profile_source = _ProfileYamlSettingsSource(
            settings_cls,
            init_settings=init_settings,
            env_settings=env_settings,
            dotenv_settings=dotenv_settings,
        )
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            profile_source,
            file_secret_settings,
        )

    @model_validator(mode="after")
    def _apply_overlay_autodiscovery(self) -> Settings:
        if self.overlay_dir is not None:
            resolved_overlay = self.overlay_dir.expanduser()
            if self.zones_config_path is None:
                candidate_zones = resolved_overlay / "zones.yaml"
                if candidate_zones.is_file():
                    self.zones_config_path = candidate_zones
            if self.local_prompts_dir is None:
                candidate_prompts = resolved_overlay / "prompts"
                if candidate_prompts.is_dir():
                    self.local_prompts_dir = candidate_prompts
                elif resolved_overlay.is_dir() and (
                    (resolved_overlay / "utterances.toml").is_file()
                    or any(not p.name.startswith(".") for p in resolved_overlay.glob("*.md"))
                ):
                    self.local_prompts_dir = resolved_overlay
        return self

    @model_validator(mode="after")
    def _warn_speculative_eou_pause(self) -> Settings:
        if self.speculative_eou_enabled and self.speculative_eou_pause_ms >= self.end_silence_ms:
            LOGGER.warning(
                "SPECULATIVE_EOU_PAUSE_MS (%d) >= END_SILENCE_MS (%d); early commit will never beat normal silence.",
                self.speculative_eou_pause_ms,
                self.end_silence_ms,
            )
        return self

    def resolved_greeting_text(self) -> str:
        return self.greeting_text.strip() or load_prompt_catalog(settings=self).greeting_default
