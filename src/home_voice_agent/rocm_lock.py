from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

REQUIRED_ROCM_SLOTS = frozenset({"stt", "llm_vision", "tts"})
EXPECTED_ROCM_KIND_BY_ROLE = {
    "recognition": "recognition",
    "speech": "speech",
}
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


class RocmProvenanceError(RuntimeError):
    """Raised when any configured or live ROCm backend slot is missing or unready."""


class RocmRuntimeLock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str
    package: str
    version: str
    speech_server: str
    llm_server_binary: str
    kernel: str
    rocm: str

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        if value != "rocm":
            raise ValueError(f"Runtime engine must be 'rocm', got {value!r}")
        return value


class RocmSlotLock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str
    runtime: str
    endpoint_path: str
    model_id: str
    alt_model_id: str | None = None
    checkpoint_revision: str | None = None
    drafter_revision: str | None = None
    draft_depth: int | None = None
    default_voice: str | None = None
    input_sample_rate_hz: int | None = None
    output_sample_rate_hz: int | None = None
    supports_vision: bool = False
    supports_slot_kv_cache: bool = False
    hip_graphs_required: bool = False
    streaming_chunk_frames: int | None = None
    device: str

    @field_validator("runtime")
    @classmethod
    def _validate_runtime(cls, value: str) -> str:
        if value not in {"pytorch_rocm", "llamacpp_rocm"}:
            raise ValueError(
                f"ROCm slot runtime must be 'pytorch_rocm' or 'llamacpp_rocm', got {value!r}"
            )
        return value

    @field_validator("checkpoint_revision", "drafter_revision")
    @classmethod
    def _validate_hex_revision(cls, value: str | None) -> str | None:
        if value is not None and not _HEX40_RE.match(value):
            raise ValueError(f"Expected 40-char lowercase hex git SHA, got {value!r}")
        return value


class RocmLockfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int
    audited_host: str
    audited_at: str
    runtime: RocmRuntimeLock
    benchmarks_summary: dict[str, Any]
    slots: dict[str, RocmSlotLock]


def load_rocm_lock(path: str | Path) -> RocmLockfile:
    lock_path = Path(path)
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RocmProvenanceError(f"Failed to read ROCm lockfile {lock_path}: {exc}") from exc

    try:
        parsed = RocmLockfile.model_validate(raw)
    except ValidationError as exc:
        raise RocmProvenanceError(f"Invalid ROCm provenance lockfile: {exc}") from exc

    missing = REQUIRED_ROCM_SLOTS - set(parsed.slots.keys())
    if missing:
        raise RocmProvenanceError(f"Missing required ROCm slots: {sorted(missing)}")
    return parsed


def _index_catalog(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]


def _match_model_entry(
    entries: list[dict[str, Any]],
    *,
    candidates: list[str],
    allow_basename_match: bool = False,
) -> tuple[str, dict[str, Any]] | None:
    by_exact = {str(item["id"]): item for item in entries}
    for cand in candidates:
        if cand in by_exact:
            return cand, by_exact[cand]
    if allow_basename_match:
        for item in entries:
            raw_id = str(item["id"])
            base = Path(raw_id).name
            for cand in candidates:
                if cand and (base == cand or cand.lower().split("/")[-1] in raw_id.lower()):
                    return raw_id, item
    return None


def verify_live_rocm_models(
    lock: RocmLockfile,
    *,
    speech_models_payload: dict[str, Any],
    llm_models_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify every locked ROCm slot is registered and ready on live PyTorch ROCm + llama-server."""
    speech_entries = _index_catalog(speech_models_payload)
    llm_entries = (
        _index_catalog(llm_models_payload) if llm_models_payload is not None else speech_entries
    )

    verified_slots: list[str] = []
    details: dict[str, dict[str, Any]] = {}

    for slot_name in sorted(lock.slots.keys()):
        slot = lock.slots[slot_name]
        candidates = [slot.model_id] + ([slot.alt_model_id] if slot.alt_model_id else [])
        if slot_name == "llm_vision":
            matched = _match_model_entry(
                llm_entries,
                candidates=candidates,
                allow_basename_match=True,
            )
            if matched is None:
                raise RocmProvenanceError(
                    f"ROCm LLM slot {slot_name!r} ({slot.model_id!r}) missing from llama-server /v1/models"
                )
            matched_id, matched_entry = matched
            owned_by = str(matched_entry.get("owned_by") or "")
            rocm_meta = matched_entry.get("rocm")
            if owned_by != "llamacpp" and not isinstance(rocm_meta, dict):
                raise RocmProvenanceError(
                    f"ROCm LLM slot {slot_name!r} ({matched_id}) rejected: expected llama.cpp or rocm server"
                )
            verified_slots.append(slot_name)
            details[slot_name] = {
                "model_id": matched_id,
                "runtime": slot.runtime,
                "registration": "ready",
            }
            continue

        matched = _match_model_entry(
            speech_entries,
            candidates=candidates,
            allow_basename_match=False,
        )
        if matched is None:
            raise RocmProvenanceError(
                f"ROCm speech slot {slot_name!r} model {slot.model_id!r} missing from live catalog"
            )
        matched_id, matched_entry = matched
        rocm_meta = matched_entry.get("rocm")
        if not isinstance(rocm_meta, dict):
            raise RocmProvenanceError(
                f"ROCm slot {slot_name!r} ({matched_id}) missing 'rocm' provenance block"
            )
        registration = str(rocm_meta.get("registration") or "")
        if registration != "ready":
            raise RocmProvenanceError(
                f"ROCm slot {slot_name!r} ({matched_id}) not ready (registration={registration!r})"
            )
        expected_kind = EXPECTED_ROCM_KIND_BY_ROLE.get(slot.role)
        actual_kind = str(rocm_meta.get("kind") or "")
        if expected_kind and actual_kind != expected_kind:
            raise RocmProvenanceError(
                f"ROCm slot {slot_name!r} kind mismatch: expected {expected_kind!r}, got {actual_kind!r}"
            )
        if slot.hip_graphs_required and not bool(rocm_meta.get("hip_graphs_captured")):
            raise RocmProvenanceError(
                f"ROCm TTS slot {slot_name!r} ({matched_id}) requires captured HIP graphs"
            )

        verified_slots.append(slot_name)
        details[slot_name] = {
            "model_id": matched_id,
            "rocm_kind": actual_kind,
            "runtime": str(rocm_meta.get("runtime") or slot.runtime),
            "registration": registration,
        }

    return {
        "ok": True,
        "engine": "rocm",
        "verified_slots": verified_slots,
        "details": details,
    }
