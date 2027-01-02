# Agent & Contributor Instructions (`home-voice-agent`)

1. **100% Local Inference & Public Hygiene:**
   - Never add cloud AI/speech SDKs (`google-genai`, `vertexai`, `openai`, `anthropic`). `tests/test_packaging_invariants.py` enforces this.
   - Never commit private LAN IPs (`192.168.x.x`), `.local` hostnames, street addresses, personal voice names, or tokens. Always pass `scripts/check_public_hygiene.py --staged` before committing.

2. **Mandatory Benchmark Standard (Similar to AMD Loom):**
   - Read and follow [`docs/benchmarks/STANDARD.md`](docs/benchmarks/STANDARD.md).
   - For **any** change touching `stacks/*.yaml`, `locks/*.json`, `prompts/`, inference engines (`src/home_voice_agent/*_engine.py`, `src/home_voice_agent/loom_text.py`), audio DSP (`src/home_voice_agent/{dsp,aec,vad}.py`, `native/`), or benchmark/eval scripts (`scripts/*bench*`, `scripts/*eval*`):
     1. Re-run the affected controlled benchmark/eval on hardware (exclusive single-KFD `maximum_queue_count=1`, `temperature=0.0`, `N >= 3` repeats, 3-bucket TTS warmup) — or explicitly justify in the commit/PR why the change cannot alter runtime latency or quality.
     2. Update the paired raw `.json` and standardized `.md` report (with valid `<!-- benchmark-meta -->` block) under `docs/benchmarks/`.
     3. Regenerate the canonical leaderboard:
        ```bash
        make bench-render
        ```
     4. Verify all automated gates before committing or opening a PR:
        ```bash
        make bench-check
        make check
        ```

3. **Do Not Edit `docs/benchmarks/README.md` by Hand:**
   - It is deterministically rendered by `scripts/render_benchmark_leaderboard.py` and verified byte-for-byte in `make bench-check`, `pytest`, pre-commit, and CI.
