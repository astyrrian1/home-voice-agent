# Decisions: Situation -> Action (Normative Source)

Single normative decision table for `home-voice-agent` — modeled after AMD Loom's `decisions.md`.
Skills hold procedures (how); this file holds decision rules (what to do). If another doc disagrees with this file, this file wins.

## Guiding Principles

1. **100% Local Inference Only:** Cloud AI/speech SDKs are prohibited. Never trade local privacy for convenience.
2. **Top-Down Waterfall Design:** Measure the full stage waterfall (`Input/STT -> LLM TTFT -> Clause/Tool Wait -> TTS TTFB = E2E 1st Audio`, plus `RTF` and `E2E Total`) and optimize the biggest bottleneck first rather than micro-optimizing a 2% stage.
3. **Cheapest Tool First:** Escalate only when the cheaper rung cannot answer:
   `offline pytest / unit test` -> `make voice-lab` -> `dry-run bench (make voice-bench / make e2e-bench)` -> `targeted GPU bench` -> `full exclusive 17-config E2E + 48-scenario Corpus v2`.
4. **Correctness Is a Gate, Never a Trade-Off:** Never loosen a gate threshold, drop errored turns (survivorship bias), or trade speed for privacy leaks, tool leaks, or failed guards.

## Gate Tiers

| Tier | When to Run | Required Checks |
| --- | --- | --- |
| `dev` | Every code/config/doc commit | `ruff check`, `ruff format --check`, `mypy`, `compileall`, `config-check`, `check_benchmarks.py`, `check_public_hygiene.py`, offline `pytest` |
| `quick` | Narrow model/prompt/TTS change | `dev` + targeted E2E batch + Suite 4 (`temperature=0.0`) on affected stack(s) |
| `full` | Promotion to default / multi-stack / engine change | `dev` + exclusive single-KFD 17-config E2E (`N >= 3` repeats, 3-bucket TTS + vision/turn warmup) + 48-scenario Corpus v2 (`temperature=0.0`) + `make bench-render` + `docs/benchmarks/decisions.jsonl` update |

## Situation -> Action Rules

| Situation | Action |
| --- | --- |
| Any task starting on `home-voice-agent` | Read `AGENTS.md`, `decisions.md`, and the matching `.agents/skills/*/SKILL.md` before editing. |
| PR touches `stacks/*.yaml`, `locks/*.json`, `prompts/`, `*_engine.py`, `loom_text.py`, `dsp`/`aec`/`vad`/`native/`, or `scripts/*bench*`/`*eval*` | Update affected `docs/benchmarks/` JSON + MD + `README.md` (`make bench-render`). Only skip when strictly hermetic (comments, typing, logging with zero runtime effect) and include `[bench-hermetic: <reason>]` in the PR body or commit message. |
| Candidate is faster but introduces any `privacy_leak > 0`, `tool_leak > 0`, or `name_only_guard_pass = false` | **Reject/park** as non-default. Record the reason and numbers in `docs/benchmarks/decisions.jsonl`. |
| Candidate wins a capability tier cleanly with `0` leaks, `0` errors, `name_only_guard_pass = true` | **Keep**; update `docs/benchmarks/decisions.jsonl` (`verdict: "keep"`), paired JSON/MD, and `make bench-render`. |
| Candidate ties within measurement noise or only helps one scenario/zone | Keep existing default; optionally expose behind per-zone override (`zones.yaml`) and log in `docs/benchmarks/decisions.jsonl`. |
| Comparing two stacks with different capabilities (vision vs text-only, EN+ES vs EN-only, audio-native vs cascaded) | **Never blend** into one headline number. Place each stack in its exact capability leaderboard (`README.md` Leaderboards 1–3, 4A/4B). |
| Benchmark turn fails or times out | Record it verbatim in `error_count` / `errors`; never silently drop it from p50/p95 or accuracy tables. |
| Change affects `native/doorbell_webrtc_apm_worker.cc` or `scripts/dev_aec_worker.py` | Preserve JSONL protocol and 45-tap polyphase `2/3` FIR parity, format to `.clang-format`, run `make build-native` (Linux/CI) + `make voice-lab` + `make calibrate-aec-delay`. |
| Completing any milestone or task | Pass `make check` + `check_public_hygiene.py --staged`, commit cleanly on your feature branch, and push to `origin` (`git push -u origin <branch>`). Never force-push, never use `--no-verify`, never merge to `main` on the owner's behalf. |
| Contested GPU / missing weights / external blocker | Do not run contended latency benchmarks and do not invent numbers. Record unavailable profiles in `UNAVAILABLE_STACKS` and escalate concrete blockers to the owner. |
