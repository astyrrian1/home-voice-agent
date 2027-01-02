# Agent & Contributor Instructions (`home-voice-agent`)

Concise always-on entry point for humans and AI agents working in `home-voice-agent`. Detailed procedures live in project-local skills under [`.agents/skills/`](.agents/skills/) (auto-discovered by Antigravity).

## Core Principles

1. **100% Local Inference & Public Hygiene:** Never add cloud AI/speech SDKs or commit private LAN IPs, `.local` hostnames, personal voice IDs, street addresses, or tokens.
2. **Agent-First Simplicity:** Prefer clean acoustic/timer configuration and externalized prompts under [`prompts/`](prompts/) over hardcoded word/regex heuristics in Python.
3. **Honest, Standardized Benchmarks:** Follow [`docs/benchmarks/STANDARD.md`](docs/benchmarks/STANDARD.md) — exclusive single-KFD GPU runs, `temperature=0.0`, `N >= 3` repeats, unblended capability/turn buckets, paired raw JSON, and deterministic leaderboards.
4. **End-to-End Delivery:** Finish assigned work through verification, clean atomic commits on your feature branch, and `git push -u origin <branch>` (never force-push, never bypass hooks, never merge to `main` on the owner's behalf, never push to unrelated upstream remotes without approval).

## Project Skills (Load Before Acting)

| Skill | When to Read |
| --- | --- |
| [`voice-agent-workflow`](.agents/skills/voice-agent-workflow/SKILL.md) | **Mandatory gate** before any code, config, stack profile, prompt, DSP/native C++, or PR change. Covers invariants, routing quirks, review tiers, and completion checks. |
| [`decisions.md`](.agents/skills/voice-agent-workflow/decisions.md) | **Single normative `situation -> action` table** (Loom-style): gate tiers, keep/park/revert rules, noise/guard policy, and escalation. |
| [`voice-agent-benchmark`](.agents/skills/voice-agent-benchmark/SKILL.md) | Running, auditing, or updating any E2E, STT, TTS, or 48-scenario Corpus v2 benchmark, editing `<!-- benchmark-meta -->` headers, or regenerating `docs/benchmarks/README.md`. |
| [`voice-agent-ops`](.agents/skills/voice-agent-ops/SKILL.md) | Building containers, checking Quadlet hardening, managing single-KFD GPU coexistence/leases, or rolling out per-zone canary overrides. |

## Non-Negotiable Invariants

- **Do not edit [`docs/benchmarks/README.md`](docs/benchmarks/README.md) by hand:** it is deterministically rendered by `scripts/render_benchmark_leaderboard.py` and verified byte-for-byte in `make bench-check`, `pytest`, pre-commit, and CI.
- **Keep `prompts/local/`, `zones.yaml`, `profile.yaml`, and non-example `.env` files untracked:** enforced by `scripts/check_public_hygiene.py` and `tests/test_packaging_invariants.py` (including zero `/Users/<name>/`, `/home/<name>/`, or `/tmp/*.lock` leaks).
- **Zero skipped tests:** offline tests must run deterministically (`tests/conftest.py` fails on skipped tests).
- **Mandatory benchmark trigger gate (enforced in CI):** any PR changing `stacks/*.yaml`, `locks/*.json`, `prompts/`, inference engines (`src/home_voice_agent/*_engine.py`, `src/home_voice_agent/loom_text.py`), audio DSP (`src/home_voice_agent/{dsp,aec,vad}.py`, `native/`), or `scripts/*bench*.py` / `scripts/*eval*.py` must update `docs/benchmarks/` (and `docs/benchmarks/decisions.jsonl` for keep/park/revert decisions) **or** include `[bench-hermetic: <reason>]` in the PR body or commit message (`scripts/check_pr_benchmark_gate.py`).

## Quick Quality Gate

```bash
make format                                     # ruff format + check --fix
make bench-render                               # regenerate docs/benchmarks/README.md
make bench-check                                # validate STANDARD.md metadata + leaderboard freshness
make check                                      # lint, format-check, mypy, compile, config-check, bench-check, pytest
python scripts/check_public_hygiene.py --staged # verify zero private data/tokens before committing
```
