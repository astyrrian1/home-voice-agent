#!/usr/bin/env python3
"""Enforce docs/benchmarks/STANDARD.md trigger-path updates on pull requests."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
HERMETIC_MARKER_RE = re.compile(r"\[bench-hermetic:\s*[^\]]{8,}\]", re.IGNORECASE)
BENCH_EVIDENCE_EXCLUDED: frozenset[str] = frozenset({"docs/benchmarks/STANDARD.md"})


def _normalize_path(raw: str) -> str:
    return raw.replace("\\", "/").lstrip("./")


def is_benchmark_trigger_path(rel_path: str) -> bool:
    """Return True when modifying ``rel_path`` can alter runtime latency or quality."""
    norm = _normalize_path(rel_path)
    p = PurePosixPath(norm)
    parts = p.parts
    if not parts:
        return False
    if parts[0] == "stacks" and len(parts) == 2 and p.suffix == ".yaml":
        return True
    if parts[0] == "locks" and len(parts) == 2 and p.suffix == ".json":
        return True
    if parts[0] == "prompts":
        return True
    if parts[0] == "native":
        return True
    if len(parts) == 3 and parts[0] == "src" and parts[1] == "home_voice_agent":
        name = p.name
        if name.endswith("_engine.py") or name in {"loom_text.py", "dsp.py", "aec.py", "vad.py"}:
            return True
    if parts[0] == "scripts" and len(parts) == 2 and p.suffix == ".py":
        name = p.name.lower()
        if "bench" in name or "eval" in name:
            return True
    return False


def is_benchmark_evidence_path(rel_path: str) -> bool:
    norm = _normalize_path(rel_path)
    return norm.startswith("docs/benchmarks/") and norm not in BENCH_EVIDENCE_EXCLUDED


def evaluate_pr_benchmark_gate(
    changed_files: Sequence[str],
    *,
    pr_body: str = "",
    commit_messages: str = "",
) -> list[str]:
    """Return error messages if trigger paths changed without benchmark evidence or waiver."""
    triggered = sorted({f for f in changed_files if is_benchmark_trigger_path(f)})
    if not triggered:
        return []
    if any(is_benchmark_evidence_path(f) for f in changed_files):
        return []
    if HERMETIC_MARKER_RE.search(pr_body) or HERMETIC_MARKER_RE.search(commit_messages):
        return []
    file_list = ", ".join(triggered)
    return [
        "Benchmark trigger path(s) modified without updating docs/benchmarks/ "
        f"or providing a hermetic waiver: {file_list}. "
        "Re-run affected benchmarks and `make bench-render`, OR include "
        "`[bench-hermetic: <reason (>=8 chars)>]` in the PR description or commit message."
    ]


def _git_output(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify PRs modifying runtime/benchmark trigger paths update docs/benchmarks/."
    )
    parser.add_argument(
        "--base-ref",
        default="origin/main",
        help="Git base ref to diff against (default: origin/main).",
    )
    parser.add_argument(
        "--head-ref",
        default="HEAD",
        help="Git head ref to diff (default: HEAD).",
    )
    parser.add_argument(
        "--pr-body-env",
        default=None,
        help="Environment variable name holding the PR description body.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)

    diff_range = f"{args.base_ref}...{args.head_ref}"
    changed_raw = _git_output(args.repo_root, "diff", "--name-only", diff_range)
    changed_files = [line.strip() for line in changed_raw.splitlines() if line.strip()]
    commit_messages = _git_output(args.repo_root, "log", "--format=%B", diff_range)
    pr_body = os.environ.get(args.pr_body_env, "") if args.pr_body_env else ""

    errors = evaluate_pr_benchmark_gate(
        changed_files,
        pr_body=pr_body,
        commit_messages=commit_messages,
    )
    if errors:
        print("PR benchmark gate failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"PR benchmark gate OK ({len(changed_files)} changed file(s) checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
