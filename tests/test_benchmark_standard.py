from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_benchmarks  # noqa: E402


def test_benchmark_standard_and_leaderboard_are_valid_and_fresh() -> None:
    errors = check_benchmarks.validate_benchmarks()
    assert errors == [], "Benchmark standard violations:\n" + "\n".join(f"  - {e}" for e in errors)
