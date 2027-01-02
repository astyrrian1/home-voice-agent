---
name: voice-agent-workflow
description: >-
  Mandatory workflow and normal-procedure gate for home-voice-agent. Load before
  editing code, stack profiles (stacks/*.yaml), locks, prompts, inference engines,
  audio DSP/native C++ workers, tests, or preparing commits and pull requests.
---

# Home Voice Agent — Mandatory Workflow & Normal Procedures

Read this skill and the normative [`decisions.md`](decisions.md) table before making non-trivial edits in `home-voice-agent`. Companion skills:
- [`voice-agent-benchmark`](../voice-agent-benchmark/SKILL.md) — controlled E2E / Corpus v2 / leaderboard procedure
- [`voice-agent-ops`](../voice-agent-ops/SKILL.md) — container builds, Quadlet hardening, single-KFD GPU safety & zone canaries

## 1. Branch, Worktree & Delivery Discipline

1. Work on a dedicated feature branch or git worktree; never edit unrelated dirty branches.
2. Finish work end-to-end: verify, commit cleanly on your feature branch, and push with `git push -u origin <branch>`.
3. **Never** force-push, rewrite shared history, pass `--no-verify`, or merge pull requests to `main` on the owner's behalf.
4. Keep every public PR free of private overlays, local absolute paths, or instance-specific configuration.

## 2. Core Architecture & Hygiene Invariants

1. **100% Local Inference Only:**
   - Never add cloud AI or cloud speech SDK dependencies or imports (`tests/test_packaging_invariants.py` enforces this across `pyproject.toml`, `src/`, `scripts/`, and `prompts/`).
2. **Public Hygiene (Hard Gate):**
   - Never commit RFC-1918 LAN addresses (use RFC 5737 `192.0.2.x` or `127.0.0.1` in examples/tests), `.local` hostnames, street addresses, personal usernames, personal custom voice IDs, or API tokens.
   - Keep residence-specific fragments in gitignored `prompts/local/` and deployment overrides in untracked `zones.yaml` / `profile.yaml` / `.env`.
   - Always run `python scripts/check_public_hygiene.py --staged` before committing.
3. **Agent-First Simplicity:**
   - Prefer clean acoustic/timer knobs and externalized prompts in `prompts/` (`concierge_system.md`, `vision_prefill.md`, `utterances.toml`) over hardcoded English word/regex heuristics in Python.
4. **Zero Skipped Tests:**
   - Every test under `tests/` runs offline and deterministically; `tests/conftest.py` fails the run if any test skips.

## 3. Stack Profiles (`stacks/*.yaml`) & Per-Zone Routing

- Every `stacks/*.yaml` profile must be public, non-secret, and pass `tests/test_stack_profiles.py`.
- When adding or removing a stack profile, account for it in `docs/benchmarks/all-configs-e2e-eval.json` **or** add an explicit entry with reason in `UNAVAILABLE_STACKS` inside `scripts/render_benchmark_leaderboard.py`, then re-run `make bench-render` and `make bench-check`.
- Per-zone overrides (`llm_model`, `tts_model`) in `zones.py` must fall back cleanly to the global stack defaults when unset and must not introduce competing state writers.
- **Instruct-only model quirk (`enable_thinking`):** Verify chat-template compatibility before setting `enable_thinking: false` on Instruct-only Omni/VLM models — unsupported thinking toggles can poison first-token logits. Test greeting and tool-calling turns with `temperature=0.0` when adding or switching a model profile.

## 4. Audio / Full-Duplex / Native C++ Worker Workflow

When modifying `native/doorbell_webrtc_apm_worker.cc`, `src/home_voice_agent/{dsp,aec,vad}.py`, or `scripts/dev_aec_worker.py`:
- Keep `native/doorbell_webrtc_apm_worker.cc` and `scripts/dev_aec_worker.py` JSONL protocol-compatible and preserve the 45-tap polyphase `2/3` FIR anti-alias resampler parity.
- Format C++ edits to `.clang-format` (2-space Google C++17, 100-column limit).
- Run `make build-native` on Linux (also checked in CI) and verify `make voice-lab` + `make calibrate-aec-delay` locally.
- Check barge-in interruption ordering and post-playback echo-tail safety before handing off.

## 5. Risk-Tiered Pre-PR Review Gate

- **Tier 1 (Low risk — localized YAML, docs, copy, straightforward tests):** Concise inline diff review checking single-writer ownership, null/`unknown`/`unavailable` safety, and disabled/OFF-state safety.
- **Tier 2 (High risk — `*_engine.py`, `loom_text.py`, `orchestrator.py`, `zones.py`, barge-in/AEC/VAD/DSP, `native/`, `Containerfile`, Quadlet, deployment/sync scripts):** Complete all three review passes over the full diff (prefer a fresh-context subagent):
  1. **Code Review:** Single-writer invariants, cross-module parity (C++ ↔ Python worker, config ↔ tests), null/error safety, zero regressions.
  2. **Adversarial Review:** OFF/disabled-state side effects, missing attributes/sensor dropouts/restarts, race conditions across barge-in/tool calls/TTS cancellation, both language/polarity paths.
  3. **Doubt-Driven Review:** Challenge every threshold, timeout, warmup assumption, and test assertion; ensure tests exercise real failure/boundary branches rather than happy-path labels.

## 6. Mandatory Completion Checklist

Run in order before committing or opening/updating a PR:

```bash
make format
make bench-render     # if any benchmark data/meta or stack coverage changed
make bench-check      # validates docs/benchmarks/STANDARD.md & README.md freshness
make check            # lint, format-check, mypy, compile, config-check, bench-check, pytest
git diff --stat       # inspect scope
python scripts/check_public_hygiene.py --staged
```

If any trigger path listed in `docs/benchmarks/STANDARD.md` was modified in a strictly hermetic way (for example, comments or typing with zero runtime behavior/latency impact), state the justification explicitly in the commit message and PR description.
