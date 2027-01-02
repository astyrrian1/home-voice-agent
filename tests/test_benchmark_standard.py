from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_benchmarks  # noqa: E402
import check_pr_benchmark_gate  # noqa: E402


def _copy_bench_fixture(tmp_path: Path) -> Path:
    dest = tmp_path / "benchmarks"
    shutil.copytree(REPO_ROOT / "docs" / "benchmarks", dest)
    return dest


def test_benchmark_standard_and_leaderboard_are_valid_and_fresh() -> None:
    errors = check_benchmarks.validate_benchmarks()
    assert errors == [], "Benchmark standard violations:\n" + "\n".join(f"  - {e}" for e in errors)


def test_check_benchmarks_catches_stale_readme(tmp_path: Path) -> None:
    bench_dir = _copy_bench_fixture(tmp_path)
    readme = bench_dir / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + "\n<!-- stale -->\n", encoding="utf-8")
    errors = check_benchmarks.validate_benchmarks(bench_dir=bench_dir)
    assert any("stale" in err for err in errors)


def test_check_benchmarks_catches_invalid_decisions_jsonl(tmp_path: Path) -> None:
    bench_dir = _copy_bench_fixture(tmp_path)
    decisions = bench_dir / "decisions.jsonl"
    decisions.write_text(
        json.dumps(
            {
                "date": "2027-01-01",
                "decision_id": "dup",
                "scope": "s",
                "verdict": "maybe",
                "reason": "bad",
            }
        )
        + "\n"
        + json.dumps(
            {
                "date": "2027-01-01",
                "decision_id": "dup",
                "scope": "s",
                "verdict": "keep",
                "reason": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    errors = check_benchmarks.validate_benchmarks(bench_dir=bench_dir)
    assert any("invalid verdict" in err for err in errors)
    assert any("duplicate decision_id" in err for err in errors)


def test_check_benchmarks_catches_methodology_and_prod_guard_regressions(tmp_path: Path) -> None:
    bench_dir = _copy_bench_fixture(tmp_path)
    e2e_path = bench_dir / "all-configs-e2e-eval.json"
    e2e = json.loads(e2e_path.read_text(encoding="utf-8"))
    for cfg in e2e["configs"]:
        if cfg["stack_profile"] == "loom-gemma4-audio":
            cfg["temperature"] = 0.7
            cfg["visitor_repeats"] = 1
            cfg["summary"]["error_count"] = 1
            break
    for pipe in e2e["suite4_pipelines"]:
        if pipe["stack_profile"] == "loom-gemma4-cascaded":
            pipe["summary"]["name_only_guard_pass"] = False
            pipe["summary"]["total_leaks"] = 2
            break
    e2e_path.write_text(json.dumps(e2e), encoding="utf-8")

    c2_path = bench_dir / "corpus-v2-eval.json"
    c2 = json.loads(c2_path.read_text(encoding="utf-8"))
    c2["pipelines"][0]["by_condition"]["clean"]["privacy_leaks"] = 1
    c2_path.write_text(json.dumps(c2), encoding="utf-8")

    errors = check_benchmarks.validate_benchmarks(bench_dir=bench_dir)
    assert any("temperature must be 0.0" in err for err in errors)
    assert any("visitor_repeats must be >= 3" in err for err in errors)
    assert any("error_count must be 0" in err for err in errors)
    assert any("name_only_guard_pass must be True" in err for err in errors)
    assert any("total_leaks must be 0" in err for err in errors)
    assert any("clean privacy_leaks must be 0" in err for err in errors)


def test_pr_benchmark_gate_boundaries() -> None:
    # Non-trigger change passes
    assert check_pr_benchmark_gate.evaluate_pr_benchmark_gate(["README.md", "docs/notes.md"]) == []

    # Trigger edit without benchmark update or waiver fails
    errs = check_pr_benchmark_gate.evaluate_pr_benchmark_gate(["stacks/loom-gemma4-audio.yaml"])
    assert len(errs) == 1
    assert "stacks/loom-gemma4-audio.yaml" in errs[0]

    # Updating STANDARD.md alone does NOT satisfy benchmark evidence
    assert (
        check_pr_benchmark_gate.evaluate_pr_benchmark_gate(
            ["prompts/concierge_system.md", "docs/benchmarks/STANDARD.md"]
        )
        != []
    )

    # Trigger edit WITH benchmark evidence passes
    assert (
        check_pr_benchmark_gate.evaluate_pr_benchmark_gate(
            ["src/home_voice_agent/loom_engine.py", "docs/benchmarks/README.md"]
        )
        == []
    )

    # Short/empty hermetic waiver fails
    assert (
        check_pr_benchmark_gate.evaluate_pr_benchmark_gate(
            ["native/doorbell_webrtc_apm_worker.cc"],
            pr_body="[bench-hermetic: n/a]",
        )
        != []
    )

    # Valid hermetic waiver in PR body or commit message passes
    assert (
        check_pr_benchmark_gate.evaluate_pr_benchmark_gate(
            ["scripts/eval_corpus_v2.py"],
            pr_body="Cleanup only [bench-hermetic: typing and docstrings only]",
        )
        == []
    )
    assert (
        check_pr_benchmark_gate.evaluate_pr_benchmark_gate(
            ["locks/loom-models.json"],
            commit_messages="chore: format lockfile [bench-hermetic: whitespace reformat only]",
        )
        == []
    )
