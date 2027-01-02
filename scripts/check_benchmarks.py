#!/usr/bin/env python3
"""Validate benchmark standardization, leaderboard freshness, and stack coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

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

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import render_benchmark_leaderboard as renderer  # noqa: E402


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

    # 4. Ensure every stacks/*.yaml profile is either benchmarked or explicitly listed
    e2e_path = bench_dir / "all-configs-e2e-eval.json"
    if e2e_path.is_file():
        e2e = json.loads(e2e_path.read_text(encoding="utf-8"))
        measured_stacks = {str(c.get("stack_profile")) for c in e2e.get("configs") or []}
        declared_unavail = {sid for sid, _, _ in renderer.UNAVAILABLE_STACKS}
        for sp in sorted(stacks_dir.glob("*.yaml")):
            sid = sp.stem
            if sid not in measured_stacks and sid not in declared_unavail:
                errors.append(
                    f"stacks/{sp.name}: stack_id {sid!r} is neither benchmarked in "
                    "all-configs-e2e-eval.json nor listed in UNAVAILABLE_STACKS"
                )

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
