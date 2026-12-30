from __future__ import annotations

import json
from pathlib import Path

import pytest

from home_voice_agent.loom_lock import (
    LoomProvenanceError,
    load_loom_lock,
    verify_live_loom_models,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


def test_committed_loom_lock_loads_and_enforces_all_loom_slots() -> None:
    lock = load_loom_lock(LOCK_PATH)

    assert lock.runtime.engine == "loom"
    assert set(lock.slots.keys()) == {"stt", "llm_vision", "tts"}
    assert lock.slots["stt"].model_id == "ibm-granite/granite-speech-5.0-470m-turboctc"
    assert lock.slots["llm_vision"].model_id == "google/gemma-4-E4B-it"
    assert lock.slots["llm_vision"].supports_vision is True
    assert lock.slots["tts"].output_sample_rate_hz == 24000


def test_load_loom_lock_rejects_non_loom_runtime(tmp_path: Path) -> None:
    payload = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    payload["slots"]["llm_vision"]["runtime"] = "llamacpp"
    bad_file = tmp_path / "bad-lock.json"
    bad_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(LoomProvenanceError, match="loom"):
        load_loom_lock(bad_file)


def test_verify_live_loom_models_accepts_ready_loom_serve_catalog() -> None:
    lock = load_loom_lock(LOCK_PATH)
    speech_catalog = {
        "object": "list",
        "data": [
            {
                "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                "loom": {"kind": "recognition", "registration": "ready"},
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-1.7B",
                "loom": {"kind": "speech", "registration": "ready"},
            },
        ],
    }
    llm_catalog = {
        "object": "list",
        "data": [
            {
                "id": "google/gemma-4-E4B-it",
                "loom": {"kind": "text", "registration": "ready"},
            }
        ],
    }

    verified = verify_live_loom_models(
        lock,
        speech_models_payload=speech_catalog,
        llm_models_payload=llm_catalog,
    )

    assert verified["ok"] is True
    assert verified["verified_slots"] == ["llm_vision", "stt", "tts"]


def test_verify_live_loom_models_rejects_non_loom_or_missing_metadata() -> None:
    lock = load_loom_lock(LOCK_PATH)
    speech_catalog = {
        "data": [
            {
                "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                "loom": {"kind": "recognition", "registration": "ready"},
            },
            {
                "id": "Qwen/Qwen3-TTS-12Hz-1.7B",
                "loom": {"kind": "speech", "registration": "ready"},
            },
        ]
    }
    # Missing `loom` block (e.g. llama-server / llamacpp endpoint masquerading as OpenAI /v1/models)
    non_loom_llm_catalog = {
        "data": [
            {
                "id": "google/gemma-4-E4B-it",
                "owned_by": "llamacpp",
            }
        ]
    }

    with pytest.raises(LoomProvenanceError, match="llm_vision"):
        verify_live_loom_models(
            lock,
            speech_models_payload=speech_catalog,
            llm_models_payload=non_loom_llm_catalog,
        )
