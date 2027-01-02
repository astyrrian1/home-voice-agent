---
name: voice-agent-benchmark
description: >-
  Controlled benchmarking, 48-scenario Corpus v2 evaluation, and canonical
  leaderboard publishing runbook for home-voice-agent (aligned with
  docs/benchmarks/STANDARD.md). Load when modifying stacks/, locks/, prompts/,
  inference engines, audio DSP/native workers, or scripts/*bench* / *eval*.
---

# Home Voice Agent — Controlled Benchmarking & Leaderboard Standard

Authoritative specification: [`docs/benchmarks/STANDARD.md`](../../../docs/benchmarks/STANDARD.md) and [`decisions.md`](../voice-agent-workflow/decisions.md). This skill is modeled after AMD Loom's benchmark methodology: reproducible, isolated, honest, and verified by CI.

## 1. Mandatory Update Triggers

Re-run affected controlled benchmarks and regenerate the leaderboard for any runtime change touching:
- `stacks/*.yaml` or `locks/*.json`
- `prompts/` (system prompt, vision prefill, tool schemas, utterances)
- Inference engines (`src/home_voice_agent/*_engine.py`, `src/home_voice_agent/loom_text.py`)
- Audio DSP / front-end (`src/home_voice_agent/{dsp,aec,vad}.py`, `native/`)
- Benchmark / eval harnesses (`scripts/*bench*`, `scripts/*eval*`)

For strictly hermetic edits (comments, typing, logging with zero runtime effect), include `[bench-hermetic: <reason>]` in the PR description or commit message (enforced by CI via `scripts/check_pr_benchmark_gate.py`), and still pass `make bench-check` and `make check`. Log every kept, reverted, parked, or baseline experiment in `docs/benchmarks/decisions.jsonl`.

## 2. Apples-to-Apples Rules (Never Compromise)

1. **Exclusive Single-KFD GPU Isolation:**
   - Run comparative batches under exclusive GPU access (`maximum_queue_count=1`, `1` KFD process, `3` queues) with zero live production contention.
   - When splitting across batches (`A|B|C|D`), include a cross-batch anchor config to detect drift.
2. **Equal Warmup:**
   - Prefix-cache warmup, discarded vision greeting + visitor turn warmup, and 3-length-bucket TTS warmup (short / medium / long) before measuring.
3. **Deterministic Quality & Repeated Latency:**
   - Set `temperature=0.0` (`Settings.loom_llm_temperature`) for quality/tool-calling/Corpus v2 runs.
   - Collect `N >= 3` repeats per visitor clip for latency p50/p95.
4. **Never Blend Incompatible Buckets:**
   - Separate **Multimodal Vision + Bilingual (EN+ES)**, **Multimodal Vision English-Only**, and **Text-Only (`vision=False`)**.
   - Separate **Vision Greeting**, **Visitor Audio (EN equal-`n` / All)**, **Tool-Calling Turns**, **Non-Tool Turns**, and **Zero-STT Event Turns**.
   - Separate **Overlapped/Contended E2E TTS TTFB** from **Standalone Microbench TTS TTFB**.
5. **WER & Language Hygiene:**
   - Report both raw and compound-normalized WER for STT (`drop-off` <-> `dropoff` <-> `drop off`).
   - Report English and Spanish TTS WER/errors separately.
6. **Honest Reporting (No Survivorship Bias):**
   - Never silently drop errored turns, timeouts, or failed guards. Record `errs`, `leaks`, and `guard` status verbatim, and keep unavailable `stacks/*.yaml` profiles listed in `UNAVAILABLE_STACKS`.

## 3. Exact Run Commands

### A. Controlled Multi-Config E2E Sweep

```bash
# Run isolated batches against the staged exclusive unified server:
PYTHONPATH=src:scripts python scripts/bench_all_voice_configs.py --batch A
PYTHONPATH=src:scripts python scripts/bench_all_voice_configs.py --batch B
PYTHONPATH=src:scripts python scripts/bench_all_voice_configs.py --batch C
PYTHONPATH=src:scripts python scripts/bench_all_voice_configs.py --batch D

# Merge raw batch outputs into canonical JSON:
PYTHONPATH=src:scripts python scripts/bench_all_voice_configs.py --merge
```

### B. 48-Scenario Corpus v2 Quality & Stress Evaluation

```bash
# Build/verify the deterministic 48-scenario audio corpus (clean, 0 dB, -3 dB, distant -16 dB, 8 kHz intercom):
PYTHONPATH=src:scripts python scripts/build_voice_eval_corpus.py

# Evaluate candidate pipelines at temperature=0.0:
PYTHONPATH=src:scripts python scripts/eval_corpus_v2.py
```

### C. Quick Dry-Run / Regression Checks (CPU / Offline)

```bash
make voice-bench   # scripts/run_voice_bench.py --dry-run
make e2e-bench     # scripts/run_e2e_doorbell_bench.py --dry-run --backend all
```

## 4. Required Metadata & Raw Artifacts

Every report `docs/benchmarks/*.md` (except `README.md` and `STANDARD.md`) starts with `# Title` followed immediately by:

```markdown
<!-- benchmark-meta
benchmark_id: <unique-kebab-slug>
status: active-canonical | historical-study
generated_at: <ISO-8601 UTC or YYYY-MM-DD>
hardware: <device / GPU / RAM summary>
runtime_invariant: single-KFD loom-serve-unified (maximum_queue_count=1)
raw_json: <relative-filename.json or none>
harness: <path to script(s)>
-->
```

Rules enforced by `scripts/check_benchmarks.py`:
- Every `active-canonical` report must commit a valid paired JSON file (`raw_json` != `none`).
- Every `docs/benchmarks/*.json` must be referenced by at least one report's `raw_json` (no orphan JSON blobs).
- Every `active-canonical` report includes Testbed/Telemetry/Methodology, Separated Capability Leaderboards, Stage-by-Stage Waterfall, and Honest Gaps/Errors/Unavailable Models.

## 5. Regenerate & Validate the Canonical Leaderboard

Never hand-edit `docs/benchmarks/README.md`. Always regenerate and validate:

```bash
make bench-render
make bench-check
make check
```
