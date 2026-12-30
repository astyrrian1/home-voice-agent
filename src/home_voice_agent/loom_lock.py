from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

REQUIRED_SLOTS = frozenset({"stt", "llm_vision", "tts"})
EXPECTED_LOOM_KIND_BY_ROLE = {
    "recognition": "recognition",
    "text_vision": "text",
    "speech": "speech",
}
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


class LoomProvenanceError(RuntimeError):
    """Raised when any configured or live model slot is missing or not served by HRX Loom."""


class LoomRuntimeLock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str
    package: str
    version: str
    server_binary: str
    lemonade_version: str
    kernel: str
    rocm: str

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        if value != "loom":
            raise ValueError(f"Runtime engine must be 'loom', got {value!r}")
        return value


class LoomSlotLock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str
    runtime: str
    endpoint_path: str
    model_id: str
    alt_model_id: str | None = None
    deployment_manifest: str | None = None
    bundle_path: str
    document_origin: str | None = None
    checkpoint_revision: str | None = None
    drafter_revision: str | None = None
    default_voice: str | None = None
    input_sample_rate_hz: int | None = None
    output_sample_rate_hz: int | None = None
    supports_vision: bool = False
    supports_loom_session: bool = False
    device: str

    @field_validator("runtime")
    @classmethod
    def _validate_runtime(cls, value: str) -> str:
        if value != "loom":
            raise ValueError(f"Slot runtime must be 'loom', got {value!r}")
        return value

    @field_validator("checkpoint_revision", "drafter_revision")
    @classmethod
    def _validate_hex_revision(cls, value: str | None) -> str | None:
        if value is not None and not _HEX40_RE.match(value):
            raise ValueError(f"Expected 40-char lowercase hex git SHA, got {value!r}")
        return value


class LoomLockfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int
    audited_host: str
    audited_at: str
    runtime: LoomRuntimeLock
    benchmarks_summary: dict[str, Any]
    slots: dict[str, LoomSlotLock]


def load_loom_lock(path: str | Path) -> LoomLockfile:
    lock_path = Path(path)
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LoomProvenanceError(f"Failed to read Loom lockfile {lock_path}: {exc}") from exc

    try:
        parsed = LoomLockfile.model_validate(raw)
    except ValidationError as exc:
        raise LoomProvenanceError(f"Invalid Loom provenance lockfile: {exc}") from exc

    missing = REQUIRED_SLOTS - set(parsed.slots.keys())
    if missing:
        raise LoomProvenanceError(f"Missing required Loom slots: {sorted(missing)}")
    return parsed


def _index_loom_catalog(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    data = payload.get("data")
    if not isinstance(data, list):
        return {}
    indexed: dict[str, dict[str, Any]] = {}
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            indexed[item["id"]] = item
    return indexed


def verify_live_loom_models(
    lock: LoomLockfile,
    *,
    speech_models_payload: dict[str, Any],
    llm_models_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify every locked slot is registered and ready on an authentic loom-serve endpoint."""
    speech_index = _index_loom_catalog(speech_models_payload)
    llm_index = (
        _index_loom_catalog(llm_models_payload) if llm_models_payload is not None else speech_index
    )

    verified_slots: list[str] = []
    details: dict[str, dict[str, str]] = {}

    for slot_name in sorted(lock.slots.keys()):
        slot = lock.slots[slot_name]
        catalog = llm_index if slot_name == "llm_vision" else speech_index
        candidates = [slot.model_id] + ([slot.alt_model_id] if slot.alt_model_id else [])
        matched_entry: dict[str, Any] | None = None
        matched_id = ""
        for candidate in candidates:
            if candidate in catalog:
                matched_entry = catalog[candidate]
                matched_id = candidate
                break
        if matched_entry is None:
            raise LoomProvenanceError(
                f"Loom slot {slot_name!r} model {slot.model_id!r} missing from live catalog"
            )

        loom_meta = matched_entry.get("loom")
        if not isinstance(loom_meta, dict):
            raise LoomProvenanceError(
                f"Loom slot {slot_name!r} ({matched_id}) missing 'loom' provenance block (non-Loom server rejected)"
            )
        registration = str(loom_meta.get("registration") or "")
        if registration != "ready":
            raise LoomProvenanceError(
                f"Loom slot {slot_name!r} ({matched_id}) not ready (registration={registration!r})"
            )
        expected_kind = EXPECTED_LOOM_KIND_BY_ROLE.get(slot.role)
        actual_kind = str(loom_meta.get("kind") or "")
        if expected_kind and actual_kind != expected_kind:
            raise LoomProvenanceError(
                f"Loom slot {slot_name!r} kind mismatch: expected {expected_kind!r}, got {actual_kind!r}"
            )

        verified_slots.append(slot_name)
        details[slot_name] = {
            "model_id": matched_id,
            "loom_kind": actual_kind,
            "registration": registration,
        }

    return {
        "ok": True,
        "engine": "loom",
        "verified_slots": verified_slots,
        "details": details,
    }
