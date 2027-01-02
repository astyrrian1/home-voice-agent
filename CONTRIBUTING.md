# Contributing to Home Voice Agent

Thank you for helping improve `home-voice-agent`! Keep changes simple, readable, well-tested, and aligned with the project's agent-first, 100% local architecture.

For concise repository invariants and project-local agent workflow skills (normal procedures, controlled benchmarking, and container/GPU ops), start at [`AGENTS.md`](AGENTS.md) and [`.agents/skills/`](.agents/skills/).

## Development Setup

Prerequisites:
- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/)
- *(Optional, Linux only)* `g++`, `pkg-config`, `libwebrtc-audio-processing-dev` (`>= 1.0`, `webrtc-audio-processing-1` on Debian Trixie+ / Ubuntu 24.10+), and `nlohmann-json3-dev` if modifying [`native/doorbell_webrtc_apm_worker.cc`](native/doorbell_webrtc_apm_worker.cc).

Bootstrap the locked virtual environment and install optional git hooks:

```bash
make sync
uv run --extra dev pre-commit install
```

On macOS or Linux systems without `libwebrtc-audio-processing-dev`, tests and local runs use [`scripts/dev_aec_worker.py`](scripts/dev_aec_worker.py), which implements the same JSONL protocol and 45-tap polyphase `2/3` FIR anti-alias resampler as the C++ worker.

## Quality Gate

Before opening a pull request or committing, run the full local check suite:

```bash
make format       # ruff format + ruff check --fix across src, tests, and scripts
make bench-render # regenerate docs/benchmarks/README.md from raw JSON + metadata
make bench-check  # verify STANDARD.md metadata, leaderboard freshness, stack coverage
make check        # ruff lint + format-check + repo-wide mypy + compileall + config-check + bench-check + pytest
```

If you modify [`native/doorbell_webrtc_apm_worker.cc`](native/doorbell_webrtc_apm_worker.cc):
- Keep formatting consistent with [`.clang-format`](.clang-format) (2-space Google C++17 style, 100-column limit).
- Keep [`scripts/dev_aec_worker.py`](scripts/dev_aec_worker.py) protocol-compatible if any JSONL fields change.
- Run `make build-native` on Linux (also verified automatically in GitHub Actions CI).

## Project Invariants

1. **100% Local Inference:** Never add cloud AI/speech SDKs (`openai`, `anthropic`, `google-genai`, `vertexai`, or cloud TTS providers).
2. **No Instance-Specific Data in Git:** Never commit private `192.168.x.x` LAN addresses, personal names, street addresses, device IDs, or tokens. Use RFC 5737 documentation addresses (`192.0.2.x`) in examples and tests, and keep personal residence fragments in gitignored `prompts/local/`. [`tests/test_packaging_invariants.py`](tests/test_packaging_invariants.py) enforces both rules automatically.
3. **Agent-First Simplicity:** Prefer clean acoustic/timer parameters and externalized prompt guidance in [`prompts/`](prompts/) over hardcoded English word/regex heuristics in Python.
4. **Zero Skipped Tests:** All tests in `tests/` must run offline and deterministically; skipped tests fail the test run by design (`tests/conftest.py`).
5. **Standardized Benchmarks & Leaderboard Gate:** Follow [`docs/benchmarks/STANDARD.md`](docs/benchmarks/STANDARD.md) on every change touching `stacks/`, `locks/`, `prompts/`, inference engines, audio DSP, or benchmark/eval scripts. Commit paired raw JSON with every `active-canonical` report, include the `<!-- benchmark-meta -->` block on all reports, regenerate [`docs/benchmarks/README.md`](docs/benchmarks/README.md) with `make bench-render`, and pass `make bench-check` (enforced in `make check`, `pytest`, pre-commit, and CI).
