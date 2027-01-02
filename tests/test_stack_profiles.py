from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from home_voice_agent.main import create_app
from home_voice_agent.settings import Settings
from home_voice_agent.stacks import (
    infer_effective_stack_id,
    list_stack_ids,
    list_stack_profiles,
    load_stack_profile,
    resolve_stack_summary,
)


def test_builtin_stack_catalog_contains_all_expected_profiles() -> None:
    ids = list_stack_ids()
    assert set(ids) >= {
        "loom-gemma4-cascaded",
        "loom-gemma4-audio",
        "loom-qwen3-omni-native",
        "loom-qwen3-omni-hybrid",
        "loom-haru4b-duplex",
        "rocm-reference",
        "openai-compat",
    }
    profiles = list_stack_profiles()
    assert len(profiles) == len(ids)
    audio_spec = load_stack_profile("loom-gemma4-audio")
    assert audio_spec.capabilities.audio_input is True
    assert audio_spec.defaults["loom_audio_input_enabled"] is True

    cascaded_spec = load_stack_profile("loom-gemma4-cascaded")
    assert cascaded_spec.capabilities.audio_input is False
    assert cascaded_spec.defaults["loom_audio_input_enabled"] is False

    haru_spec = load_stack_profile("loom-haru4b-duplex")
    assert haru_spec.capabilities.full_duplex_ws is True
    assert haru_spec.capabilities.native_tools is False


def test_active_stack_yaml_overrides_profile_yaml_without_losing_household_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STACK_PROFILE", raising=False)
    monkeypatch.delenv("INFERENCE_BACKEND", raising=False)
    monkeypatch.delenv("LOOM_AUDIO_INPUT_ENABLED", raising=False)

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "profile.yaml").write_text(
        "\n".join(
            [
                "passive_mode: true",
                "loom_audio_input_enabled: true",
                "loom_tts_voice: custom_voice",
                "aec_stream_delay_ms: 120",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (overlay / "active-stack.yaml").write_text(
        "stack_profile: loom-gemma4-cascaded\n",
        encoding="utf-8",
    )

    cfg = Settings(overlay_dir=overlay)
    assert cfg.stack_profile == "loom-gemma4-cascaded"
    assert cfg.inference_backend == "loom"
    assert cfg.loom_audio_input_enabled is False
    # Household keys from profile.yaml stay intact
    assert cfg.loom_tts_voice == "custom_voice"
    assert cfg.aec_stream_delay_ms == 120


def test_env_stack_profile_overrides_profile_yaml_and_active_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "profile.yaml").write_text(
        "loom_audio_input_enabled: true\nloom_tts_voice: voice_a\n",
        encoding="utf-8",
    )
    (overlay / "active-stack.yaml").write_text(
        "stack_profile: loom-gemma4-audio\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("STACK_PROFILE", "rocm-reference")
    cfg = Settings(overlay_dir=overlay)
    assert cfg.stack_profile == "rocm-reference"
    assert cfg.inference_backend == "rocm"
    assert cfg.rocm_speech_url == "http://127.0.0.1:13330"
    assert cfg.rocm_llm_url == "http://127.0.0.1:13331"
    assert cfg.loom_tts_voice == "voice_a"


def test_profile_yaml_stack_allows_profile_field_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STACK_PROFILE", raising=False)
    monkeypatch.delenv("LOOM_LLM_URL", raising=False)

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "profile.yaml").write_text(
        "stack_profile: loom-gemma4-audio\nloom_llm_url: http://127.0.0.1:14444\n",
        encoding="utf-8",
    )

    cfg = Settings(overlay_dir=overlay)
    assert cfg.stack_profile == "loom-gemma4-audio"
    assert cfg.loom_audio_input_enabled is True
    assert cfg.loom_llm_url == "http://127.0.0.1:14444"


def test_secret_keys_rejected_in_active_stack_and_overlay_stack_files(tmp_path: Path) -> None:
    overlay = tmp_path / "overlay"
    (overlay / "stacks").mkdir(parents=True)
    (overlay / "active-stack.yaml").write_text(
        "stack_profile: loom-gemma4-audio\nha_token: forbidden\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Secret key"):
        Settings(overlay_dir=overlay)

    (overlay / "active-stack.yaml").unlink()
    (overlay / "stacks" / "loom-gemma4-audio.yaml").write_text(
        "defaults:\n  inference_api_key: supersecret\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Secret key"):
        load_stack_profile("loom-gemma4-audio", overlay_dir=overlay)


def test_unknown_stack_profile_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="Unknown stack_profile"):
        Settings(stack_profile="does-not-exist")


def test_v1_stack_and_healthz_expose_public_stack_metadata_without_urls() -> None:
    cfg = Settings(passive_mode=True, stack_profile="loom-qwen3-omni-hybrid")
    assert infer_effective_stack_id(cfg) == "loom-qwen3-omni-hybrid"
    summary = resolve_stack_summary(cfg)
    assert summary.stack_profile == "loom-qwen3-omni-hybrid"
    assert summary.capabilities.audio_input is True
    assert summary.capabilities.native_audio_output is False
    assert summary.capabilities.custom_voice_tts is True

    app = create_app(settings=cfg)
    with TestClient(app) as client:
        hz = client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json()["stack_profile"] == "loom-qwen3-omni-hybrid"
        assert hz.json()["inference_backend"] == "loom_omni"

        st = client.get("/v1/stack")
        assert st.status_code == 200
        body = st.json()
        assert body["stack_profile"] == "loom-qwen3-omni-hybrid"
        assert body["estimated_gtt_gb"] == pytest.approx(25.4)
        assert "loom-haru4b-duplex" in body["available_stacks"]
        assert "http://" not in st.text
        assert "ws://" not in st.text


def test_exhaustive_voice_stack_profiles_load_cleanly() -> None:
    expected = {
        "loom-gemma4-audio",
        "loom-gemma4-cascaded",
        "loom-gemma4-audio-omni-speech",
        "loom-qwen3-omni-thinker-hybrid",
        "loom-qwen3-omni-cascaded",
        "loom-qwen3-omni-speech",
        "loom-qwen35-4b-cascaded",
        "loom-qwen4-35b-cascaded",
        "loom-gemma4-audio-tts-custom-q4",
        "loom-qwen3-omni-tts-custom-q4",
        "loom-gemma4-audio-tts-base-q8",
        "loom-qwen3-omni-tts-base-q8",
        "loom-gemma4-audio-kokoro",
        "loom-qwen3-omni-kokoro",
        "loom-gemma4-cascaded-qwen3-asr",
        "loom-gemma4-cascaded-moonshine",
    }
    ids = set(list_stack_ids())
    assert expected <= ids
    for stack_id in sorted(expected):
        cfg = Settings(passive_mode=True, stack_profile=stack_id)
        assert cfg.stack_profile == stack_id
        spec = load_stack_profile(stack_id)
        if stack_id == "loom-qwen4-35b-cascaded":
            assert spec.capabilities.vision is False
            assert cfg.loom_vision_enabled is False
        if "kokoro" in stack_id:
            assert cfg.loom_tts_model == "kokoro-82m"
            assert cfg.loom_tts_supports_instructions is False
        if "custom-q4" in stack_id:
            assert cfg.loom_tts_supports_instructions is True
