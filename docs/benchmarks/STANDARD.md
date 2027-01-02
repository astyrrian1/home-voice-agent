# Benchmark & Evaluation Standard (`home-voice-agent`)

All benchmarks, evaluations, and leaderboard numbers committed under `docs/benchmarks/` follow this mandatory format and reproducibility gate — enforced automatically by `scripts/check_benchmarks.py`, `tests/test_benchmark_standard.py`, `make check`, `.pre-commit-config.yaml`, and GitHub Actions CI.

## 1. Required Metadata Block

Every Markdown report under `docs/benchmarks/*.md` (excluding `README.md` and `STANDARD.md`) **must** include the following HTML comment block immediately after its `# Title` line:

```markdown
<!-- benchmark-meta
benchmark_id: <unique-kebab-slug>
status: active-canonical | historical-study
generated_at: <ISO-8601 UTC or YYYY-MM-DD>
hardware: <device / GPU / RAM summary>
runtime_invariant: <e.g. single-KFD loom-serve-unified (maximum_queue_count=1)>
raw_json: <relative-filename.json or none>
harness: <path to script(s) that produced the data>
-->
```

Rules:
- `benchmark_id` must be unique across `docs/benchmarks/*.md`.
- `status` must be either `active-canonical` or `historical-study`.
- Every `active-canonical` report **must** commit a paired, valid JSON file in `docs/benchmarks/` (`raw_json` cannot be `none`).
- Every `docs/benchmarks/*.json` file must be referenced by at least one report's `raw_json` (no orphan data blobs).
- Every report must be indexed in [`docs/benchmarks/README.md`](./README.md) (generated deterministically by `make bench-render`).

## 2. Required Sections for Active Reports

Every `active-canonical` report must include:
1. **Testbed, Telemetry & Methodology:** Hardware specs, KFD process/queue count, GTT usage before/after, isolation mode (exclusive GPU lease vs shared), warmup policy, decoding `temperature`, and repeat count (`N`).
2. **Separated Capability Leaderboards:** Never mix fundamentally different capabilities or turn types into a single blended headline number:
   - Separate **Multimodal Vision + Bilingual (EN+ES)**, **Multimodal Vision English-Only**, and **Text-Only (`vision=False`)**.
   - Separate **Vision Greeting**, **Visitor Audio (EN equal-`n` / All)**, **Tool-Calling Turns**, **Non-Tool Turns**, and **Zero-STT Event Turns**.
   - Separate **Overlapped/Contended E2E TTS TTFB** from **Standalone Microbench TTS TTFB**.
3. **Stage-by-Stage & Per-Turn Breakdown:** Full latency waterfall (`Input/STT -> LLM TTFT -> Clause/Tool Wait -> TTS TTFB = E2E 1st Audio`, plus `LLM Total`, `TTS Total`, `RTF`, and `E2E Total`) and per-turn rows traceable to raw JSON.
4. **Honest Gaps, Observed Errors & Unavailable Models:** Never cherry-pick, drop errored turns silently (survivorship bias), or hide regressions/unsupported capabilities. Explicitly document every unavailable `stacks/*.yaml` profile.

## 3. Apples-to-Apples Rules

1. **100% Local Inference Only:** Cloud AI/speech SDKs (`google-genai`, `vertexai`, `openai`, `anthropic`) are prohibited by `tests/test_packaging_invariants.py`.
2. **Single-KFD Isolation:** Run all comparative batches under exclusive GPU control (`maximum_queue_count=1`, `1` KFD process, `3` queues) with zero live production contention. Include a cross-batch anchor check when splitting into multiple batches.
3. **Equal Warmup:** Run prefix-cache warmup, discarded vision greeting + visitor turn warmup, and 3-length-bucket TTS warmup (short / medium / long) before timing.
4. **Deterministic Quality & Repeated Latency:** Use `temperature=0.0` (`Settings.loom_llm_temperature`) for quality/decision evaluations and `N >= 3` repeats per visitor clip for latency p50/p95.
5. **WER & Language Hygiene:** Report both raw and compound-normalized WER (`drop-off` ↔ `dropoff` ↔ `drop off`) for STT, and separate English vs Spanish WER/errors for TTS.
6. **Public Hygiene:** Zero private household names, custom personal voice names, street addresses, RFC-1918 LAN IPs, `.local` hostnames, or tokens (`scripts/check_public_hygiene.py`).

## 4. Mandatory Update Triggers (Required for All Changes)

Similar to AMD Loom's benchmark gates, any PR or change modifying any of the following **must** update affected benchmarks, regenerate the published leaderboard, and pass all checks:
- `stacks/*.yaml` or `locks/*.json`
- `prompts/` (system prompt, vision prefill, tool schemas, utterances)
- Inference engines (`src/home_voice_agent/*_engine.py`, `src/home_voice_agent/loom_text.py`)
- Audio DSP / front-end (`src/home_voice_agent/{dsp,aec,vad}.py`, `native/`)
- Benchmark / eval harnesses (`scripts/*bench*`, `scripts/*eval*`)

Required commands before committing/opening a PR:

```bash
make bench-render   # Regenerate docs/benchmarks/README.md from raw JSON + metadata
make bench-check    # Validate STANDARD.md metadata, leaderboard freshness, stack coverage, no orphans
make check          # Full lint, format-check, typecheck, compile, config-check, bench-check, pytest
```

If a change in one of the paths above is strictly hermetic (e.g., logging, comments, or typing with zero runtime latency/behavior change), include `[bench-hermetic: <reason>]` in the PR description or commit message so the hard CI trigger gate (`scripts/check_pr_benchmark_gate.py`) allows it, and still pass `make bench-check` and `make check`.

All kept, reverted, parked, and baseline decisions must be appended to [`decisions.jsonl`](./decisions.jsonl) (validated in `scripts/check_benchmarks.py` alongside `temperature == 0.0`, `visitor_repeats >= 3`, zero leaks, and production-stack guard verdicts).
