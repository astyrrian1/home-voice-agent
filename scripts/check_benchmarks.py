#!/usr/bin/env python3
"""Validate benchmark standardization, leaderboard freshness, and stack coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "docs" / "benchmarks"
STACKS_DIR = REPO_ROOT / "stacks"

REQUIRED_META_KEYS: tuple[str, ...] = (
    "benchmark_id",
    "status",
    "generated_at",
    "hardware",
    "runtime_invariant",
    "raw_json",
    "harness",
)
VALID_STATUSES: frozenset[str] = frozenset({"active-canonical", "historical-study"})
VALID_DECISION_VERDICTS: frozenset[str] = frozenset({"keep", "revert", "park", "baseline"})
REQUIRED_DECISION_KEYS: tuple[str, ...] = ("date", "decision_id", "scope", "verdict", "reason")
PRODUCTION_STACKS: tuple[str, ...] = ("loom-gemma4-audio", "loom-gemma4-cascaded")

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import render_benchmark_leaderboard as renderer  # noqa: E402


def _validate_decisions_jsonl(bench_dir: Path) -> list[str]:
    errors: list[str] = []
    decisions_path = bench_dir / "decisions.jsonl"
    if not decisions_path.is_file():
        return ["Missing docs/benchmarks/decisions.jsonl"]
    lines = [
        (idx, ln.strip())
        for idx, ln in enumerate(decisions_path.read_text(encoding="utf-8").splitlines(), 1)
        if ln.strip()
    ]
    if not lines:
        return ["docs/benchmarks/decisions.jsonl must contain at least one decision record"]
    seen_ids: set[str] = set()
    for line_no, raw in lines:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"decisions.jsonl:{line_no}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"decisions.jsonl:{line_no}: expected JSON object")
            continue
        missing = [
            k
            for k in REQUIRED_DECISION_KEYS
            if not isinstance(obj.get(k), str) or not obj[k].strip()
        ]
        if missing:
            errors.append(
                f"decisions.jsonl:{line_no}: missing/empty string key(s): {', '.join(missing)}"
            )
        verdict = obj.get("verdict")
        if isinstance(verdict, str) and verdict not in VALID_DECISION_VERDICTS:
            errors.append(
                f"decisions.jsonl:{line_no}: invalid verdict {verdict!r} "
                f"(expected {sorted(VALID_DECISION_VERDICTS)})"
            )
        did = obj.get("decision_id")
        if isinstance(did, str) and did.strip():
            if did in seen_ids:
                errors.append(f"decisions.jsonl:{line_no}: duplicate decision_id {did!r}")
            seen_ids.add(did)
    return errors


def _validate_e2e_invariants(e2e_path: Path, stacks_dir: Path) -> list[str]:
    errors: list[str] = []
    if not e2e_path.is_file():
        return errors
    e2e = json.loads(e2e_path.read_text(encoding="utf-8"))
    if e2e.get("benchmark_version") != "v2-controlled-exclusive":
        errors.append(
            "all-configs-e2e-eval.json: benchmark_version must be 'v2-controlled-exclusive'"
        )

    configs = e2e.get("configs") or []
    configs_by_stack: dict[str, list[dict[str, Any]]] = {}
    for cfg in configs:
        cid = str(cfg.get("config_id") or "<unknown>")
        stack_id = str(cfg.get("stack_profile") or "")
        configs_by_stack.setdefault(stack_id, []).append(cfg)
        if cfg.get("temperature") != 0.0:
            errors.append(
                f"all-configs-e2e-eval.json ({cid}): temperature must be 0.0, got {cfg.get('temperature')!r}"
            )
        repeats = cfg.get("visitor_repeats")
        if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 3:
            errors.append(
                f"all-configs-e2e-eval.json ({cid}): visitor_repeats must be >= 3, got {repeats!r}"
            )
        summary = cfg.get("summary") or {}
        if summary.get("total_tool_leaks", 0) != 0:
            errors.append(
                f"all-configs-e2e-eval.json ({cid}): total_tool_leaks must be 0, got {summary.get('total_tool_leaks')!r}"
            )

    suite4 = e2e.get("suite4_pipelines") or []
    suite4_by_stack: dict[str, list[dict[str, Any]]] = {}
    for pipe in suite4:
        stack_id = str(pipe.get("stack_profile") or "")
        suite4_by_stack.setdefault(stack_id, []).append(pipe)

    for prod_stack in PRODUCTION_STACKS:
        matches = configs_by_stack.get(prod_stack, [])
        if not matches:
            errors.append(
                f"all-configs-e2e-eval.json: missing production stack {prod_stack!r} in configs"
            )
        else:
            for cfg in matches:
                cid = str(cfg.get("config_id") or prod_stack)
                summary = cfg.get("summary") or {}
                if summary.get("error_count") != 0:
                    errors.append(
                        f"all-configs-e2e-eval.json ({cid}): production stack error_count must be 0, got {summary.get('error_count')!r}"
                    )
        s4_matches = suite4_by_stack.get(prod_stack, [])
        if not s4_matches:
            errors.append(
                f"all-configs-e2e-eval.json: missing production stack {prod_stack!r} in suite4_pipelines"
            )
        else:
            for pipe in s4_matches:
                pid = str(pipe.get("pipeline_id") or prod_stack)
                if pipe.get("temperature") != 0.0:
                    errors.append(
                        f"all-configs-e2e-eval.json suite4 ({pid}): temperature must be 0.0"
                    )
                s4_sum = pipe.get("summary") or {}
                if s4_sum.get("name_only_guard_pass") is not True:
                    errors.append(
                        f"all-configs-e2e-eval.json suite4 ({pid}): name_only_guard_pass must be True"
                    )
                if s4_sum.get("total_leaks") != 0:
                    errors.append(
                        f"all-configs-e2e-eval.json suite4 ({pid}): total_leaks must be 0, got {s4_sum.get('total_leaks')!r}"
                    )

    # Ensure every stacks/*.yaml profile is either benchmarked or explicitly listed
    measured_stacks = {str(c.get("stack_profile")) for c in configs}
    declared_unavail = {sid for sid, _, _ in renderer.UNAVAILABLE_STACKS}
    for sp in sorted(stacks_dir.glob("*.yaml")):
        sid = sp.stem
        if sid not in measured_stacks and sid not in declared_unavail:
            errors.append(
                f"stacks/{sp.name}: stack_id {sid!r} is neither benchmarked in "
                "all-configs-e2e-eval.json nor listed in UNAVAILABLE_STACKS"
            )
    return errors


def _validate_corpus_v2_invariants(corpus_path: Path) -> list[str]:
    errors: list[str] = []
    if not corpus_path.is_file():
        return errors
    c2 = json.loads(corpus_path.read_text(encoding="utf-8"))
    if c2.get("temperature") != 0.0:
        errors.append(
            f"corpus-v2-eval.json: temperature must be 0.0, got {c2.get('temperature')!r}"
        )
    for pipe in c2.get("pipelines") or []:
        pid = str(pipe.get("pipeline_id") or "<unknown>")
        clean = (pipe.get("by_condition") or {}).get("clean") or {}
        for key in ("privacy_leaks", "tool_leaks", "errors"):
            if clean.get(key) != 0:
                errors.append(
                    f"corpus-v2-eval.json ({pid}): clean {key} must be 0, got {clean.get(key)!r}"
                )
    return errors


def validate_benchmarks(
    *,
    bench_dir: Path = BENCH_DIR,
    stacks_dir: Path = STACKS_DIR,
) -> list[str]:
    errors: list[str] = []
    standard_path = bench_dir / "STANDARD.md"
    readme_path = bench_dir / "README.md"
    if not standard_path.is_file():
        errors.append("Missing docs/benchmarks/STANDARD.md")
    if not readme_path.is_file():
        errors.append("Missing docs/benchmarks/README.md (run `make bench-render`)")
        return errors

    # 1. Verify README.md matches deterministic generator output byte-for-byte
    expected_readme = renderer.render_leaderboard(bench_dir)
    if readme_path.read_text(encoding="utf-8") != expected_readme:
        errors.append(
            "docs/benchmarks/README.md is stale vs raw JSON/metadata; run `make bench-render`"
        )
    readme_text = readme_path.read_text(encoding="utf-8")

    # 2. Validate every report's benchmark-meta block and JSON linkage
    seen_ids: set[str] = set()
    referenced_jsons: set[str] = set()
    reports = sorted(
        p for p in bench_dir.glob("*.md") if p.name not in {"README.md", "STANDARD.md"}
    )
    for rp in reports:
        meta = renderer.parse_benchmark_meta(rp)
        if meta is None:
            errors.append(f"{rp.name}: missing <!-- benchmark-meta ... --> block")
            continue
        missing = [k for k in REQUIRED_META_KEYS if not meta.get(k)]
        if missing:
            errors.append(f"{rp.name}: missing metadata key(s): {', '.join(missing)}")
        bid = meta.get("benchmark_id", "")
        if bid in seen_ids:
            errors.append(f"{rp.name}: duplicate benchmark_id {bid!r}")
        elif bid:
            seen_ids.add(bid)
        status = meta.get("status", "")
        if status not in VALID_STATUSES:
            errors.append(
                f"{rp.name}: invalid status {status!r} (expected {sorted(VALID_STATUSES)})"
            )
        raw_json = meta.get("raw_json", "none")
        if status == "active-canonical" and raw_json == "none":
            errors.append(f"{rp.name}: active-canonical reports must specify a paired raw_json")
        if raw_json != "none":
            referenced_jsons.add(raw_json)
            jp = bench_dir / raw_json
            if not jp.is_file():
                errors.append(f"{rp.name}: raw_json {raw_json!r} does not exist")
            else:
                try:
                    json.loads(jp.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    errors.append(f"{rp.name}: raw_json {raw_json!r} is invalid JSON: {exc}")
        if rp.name not in readme_text:
            errors.append(f"{rp.name}: not linked in docs/benchmarks/README.md")

    # 3. Reject orphan JSON files in docs/benchmarks/
    for jp in sorted(bench_dir.glob("*.json")):
        if jp.name not in referenced_jsons:
            errors.append(f"{jp.name}: orphan JSON not referenced by any report's raw_json")

    # 4. Validate decisions.jsonl, canonical E2E & Corpus v2 invariants, and stack coverage
    errors.extend(_validate_decisions_jsonl(bench_dir))
    errors.extend(_validate_e2e_invariants(bench_dir / "all-configs-e2e-eval.json", stacks_dir))
    errors.extend(_validate_corpus_v2_invariants(bench_dir / "corpus-v2-eval.json"))

    return errors


def main() -> int:
    errors = validate_benchmarks()
    if errors:
        print("Benchmark standard violations detected:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(
        "Benchmark standard OK: metadata, leaderboard freshness, JSON links, and stack coverage verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
