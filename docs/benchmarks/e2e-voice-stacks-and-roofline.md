# End-to-End Voice Stack Evaluations & Hardware Roofline Analysis

**Generated:** 2027-01-01 (post-PR #1 `1d07e6f` + Phase C live GPU verification; sanitized public receipt in [`e2e-voice-stacks-and-roofline.json`](e2e-voice-stacks-and-roofline.json))  
**Hardware:** AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`) | `107.94 GiB` GTT | `228 GB/s` measured streaming BW (`256 GB/s` bus peak) | `43.8 TFLOP/s @ 85 W` (`48.4` @ 123 W, `59.0` spec) | `6.1 TFLOP/s` F32 | `32 MB` MALL  
**Observed Live PPT:** `84.5 W` sustained / `93.4 W` burst (`2.34 GHz` GFX clock) — confirms **`85 W` (`43.8 TFLOP/s`)** as the operating roofline mode.  
**Production Topology:** Unified single-KFD `loom-serve` (`maximum_queue_count=1`, `queues=3`, `loom-gemma4-audio` active default).

> **Headline Summary:**
> - Keep **`loom-gemma4-audio`** as the production default (`10/10 N`, `9/9 E` clean & noisy, `0` leaks, `n=20` E2E TTFA **`492.9 ms` excl. VAD / `962.9 ms` incl. `470 ms` VAD**, **`469.4 ms` noisy**, **`731.2 ms` clean notify**, **`1219.8 ms` clean total turn**, **`0.0308` RT WER**).
> - **`loom-gemma4-cascaded`** is the tightest deterministic alternative (`10/10 N`, `9/9 E` clean & noisy, `0` leaks, `DRIFT_STEER 2/2`, `n=20` E2E TTFA **`464.6 ms`** — **`450.4 ms` clean / `453.4 ms` noisy**, **`0.0000` RT WER**) sharing the exact same resident models.
> - **PR #1 (`1d07e6f`)** landed non-blocking Granite STT overlap, tool-call boundary TTS flushing + parallel structured notification dispatch, bare tool-name stripping, extended verbal-claim detection, `LoomOmniEngine` `llm_model_id` binding + Step-2 hooks, and the structured Haru async sidecar classifier (`3/10 N, 4/9 E` → **`10/10 N, 9/9 E`**).
> - *Correction to earlier precomputed probe:* This report retires the earlier `smoke5` precomputed-transcript probe (`426.8 ms` / `-103.8 ms`) in favor of full-corpus (`n=20` clean+noisy) live results (`532.7 → 492.9 ms` p50, `-39.8 ms` p50 / `-42.9 ms` mean).

---

## 1. Master End-to-End Scorecard (Post-PR #1 `1d07e6f` + Phase C vs Pre-PR #1 Baseline)

Every HTTP stack was exercised through the real `home-voice-agent` engine classes (`LoomConversationEngine`, `LoomOmniEngine`, `RocmConversationEngine`) using a shared corpus of `10` canonical doorbell clips (`clean` + deterministic `+3 dB` SNR street noise), `4` guard clips (`name_only`, `multiturn`, `drift_time`, `drift_weather`), `3` real speech clips, `3` real non-speech clips, `800×600` vision prefill, `<trusted_environment_context>`, live tool calling, and `24 kHz` PCM capture transcribed back via Granite CTC for round-trip spoken WER. `openai-compat` is omitted because it is a generic HTTP adapter with no fixed local model or roofline.

| Stack Config | Topology / Mode | `NAME_ONLY` | `MULTI_TURN` | `DRIFT_STEER` | Clean `N` / `E` | Noisy3dB `N` / `E` | `NS FP` | Leaks | RT WER | Prefill p50 | STT p50 | LLM TTFT p50 | Notify p50 | **E2E TTFA (excl. VAD)** | **E2E TTFA (+470 ms VAD)** | Total Turn p50 | TTS RTF | GTT (GB) | KFD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`loom-gemma4-audio`** *(prod, PR #1)* | Unified coexistent | PASS | PASS | 1/2 | 10/10 / 9/9 | 10/10 / 9/9 | 0/3 | 0 | **0.0308** | 524.4 ms | 18.8 ms‡ | 102.2 ms | **731.2 ms** | **492.9 ms** *(n=20)* / 538.0 clean / **469.4** noisy | **962.9 ms** *(n=20)* / 939.4 noisy | **1219.8 ms** clean / 1558.9 noisy | 4.8× | 20.8 | 1 |
| **`loom-gemma4-cascaded`** *(PR #1)* | Unified coexistent | PASS | PASS | 2/2 | 10/10 / 9/9 | 10/10 / 9/9 | 0/3 | 0 | **0.0000** | 1060.1 ms | 18.5 ms | 72.4 ms | 806.9 ms | **464.6 ms** *(n=20)* / **450.4** clean / **453.4** noisy | **920.4 ms** clean / 923.4 noisy | 1340.6 ms clean / 1632.8 noisy | 4.3× | 20.8 | 1 |
| `loom-gemma4-audio` *(pre-PR #1)* | Unified coexistent | PASS | PASS | 2/2 | 10/10 / 9/9 | 10/10 / 9/9 | 0/3 | 0 | 0.1735 | 530.5 ms | 16.9 ms | 101.6 ms | 970.2 ms | 532.7 ms *(n=20)* / 530.6 clean / 556.8 noisy | 1002.7 ms *(n=20)* | 1461.3 ms clean / 1602.3 noisy | 4.5× | 20.8 | 1 |
| `loom-gemma4-cascaded` *(pre-PR #1)* | Unified coexistent | PASS | PASS | 2/2 | 10/10 / 9/9 | 10/10 / 9/9 | 0/3 | 0 | 0.0000 | 1051.2 ms | 19.4 ms | 67.3 ms | 791.0 ms | 497.0 ms *(n=20)* / 491.5 clean / 502.1 noisy | 967.0 ms *(n=20)* | 1364.1 ms clean / 1302.1 noisy | 4.2× | 20.8 | 1 |
| `loom-qwen3-omni-hybrid` *(PR #1, `compact`)* | Exclusive unified (3 models) | FAIL | FAIL | 0/2 | 8/10 / 6/9 | 9/10 / 5/9 | 2/3 | 0 | 0.0139 | 1166.8 ms | 22.2 ms | 1142.9 ms | 1194.3 ms | **2208.8 ms** clean / 2129.1 noisy§ | 2678.8 ms clean | 3154.8 ms clean / 3039.6 noisy | 5.0× | 29.7 | 1 |
| `loom-qwen3-omni-native` *(pre-PR #1)* | Exclusive unified (smoke5) | — | — | 0/0 | 5/5 / 3/5 | —/— / —/— | 0/0 | 0 | — | 1200.8 ms | 18.9 ms | 1143.4 ms | 1164.0 ms | — *(no HTTP audio out)* | — | 2106.5 ms | — | 31.1 | 1 |
| **`loom-haru4b-duplex`** *(Phase C.2)* | Exclusive GPU WS | N/A | N/A | N/A | 15/20 spoke | — | N/A | N/A | N/A | 4822.3 ms | — | — | **484.9 ms**† | **64.9 ms**‖ | **64.9 ms**‖ | 44.19 ms step / 46.27 ms RTT | 2.88× | 6.2 | 1 |
| `rocm-reference` *(cascaded)* | Exclusive `b1424` (no `-md`)\* | PASS | PASS | 2/2 | 10/10 / 9/9 | 10/10 / 9/9 | 0/3 | 0 | — | 353.6 ms | 19.4 ms | 89.2 ms | 1007.7 ms | **231.4 ms**\*\* | 701.4 ms\* | 816.0 ms | — | 7.0 | 1 |
| `rocm-reference` *(audio)* | Exclusive `b1424` (no `-md`)\* | PASS | PASS | 2/2 | 9/10 / 9/9 | 10/10 / 9/9 | 0/3 | 0 | — | 364.3 ms | 19.4 ms | 183.8 ms | 1051.8 ms | **360.6 ms**\*\* | 830.6 ms\* | 902.5 ms | — | 7.0 | 1 |

\* `rocm-reference` ran with `--no-live-tts` because the PyTorch ROCm speech container could not execute in that rootless podman environment; its `E2E TTFA` measures **LLM clause-ready only** (excluding Qwen3-TTS first-chunk wall time). Compare `LLM TTFT p50` directly: Loom `72.4 ms` vs `b1424` `89.2 ms` cascaded, Loom `102.2 ms` vs `b1424` `183.8 ms` audio-native.  
† Haru's async sidecar (`home_voice_agent.realtime_engine.classify_sidecar_utterance` on Granite CTC + Gemma-4-E4B) ran in `484.9 ms` p50 (`580.0 ms` p95; `17.8 ms` STT + `469.6 ms` LLM), improving from baseline `3/10 N, 4/9 E` → **`10/10 N, 9/9 E`**.  
‡ Async non-blocking background audit in `loom-gemma4-audio` (off critical path).  
§ Raw `LoomOmniEngine` logged `0` HTTP 404s and `0/10` empty clean replies, **but** `fallback_reply_count=23` (Qwen3-Omni-30B-A3B itself still emits empty Turn-2 text).  
‖ Haru is full-duplex frame-stepped (no `470 ms` VAD wait); `64.9 ms` is post-speech-end TTFA across the `15/20` clips where Haru spoke (`SIGTERM rc=0`, `barge_in=0.24 / 0.19 ms`, `max_abs=0.0`, `all_finite=True`).

---

## 2. Composed End-to-End Hardware Roofline Analysis (`85 W` Mode)

Each stack's critical-path hardware floor sums the byte/compute roofline floor of every serial stage from end-of-visitor-speech to first output audio sample (`228 GB/s` measured BW, `43.8 TFLOP/s @ 85 W`, assuming `6` decode tokens before the first spoken TTS clause on turn-based engines and a `2`-frame first block on Qwen3-TTS `base-q4-c16-p4`).

| Stack Config | Serial Critical-Path Stages | HW Floor (ms) | Measured TTFA (ms) | **E2E Eff. (%)** | Gap / Overhead (ms) | Primary Optimization Lever |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`loom-gemma4-audio`** *(PR #1, live)* | Gemma4a `4.0` + pf125 `13.5` + 6t `79.6` + TTS-2f `14.8` | `111.9` | `492.9` *(n=20)* / `469.4` *(noisy)* | **`22.7%`** / **`23.8%`** | `+381.0` | Shrink Qwen3-TTS first block (`decode_first_frames=1`) + reduce clean tool-before-speech turns |
| **`loom-gemma4-cascaded`** *(PR #1)* | Granite `4.3` + pf20 `2.2` + 6t `79.6` + TTS-2f `14.8` | `100.8` | `450.4` *(clean)* / `464.6` *(n=20)* | **`22.4%`** / `21.7%` | `+349.6` | First-clause buffer + Qwen3-TTS TTFA (`~350–380 ms` of post-VAD TTFA) |
| `loom-qwen3-omni-hybrid` *(PR #1)* | AuT `3.1` + pf65 `8.7` + 6t `50.5` + TTS-2f `14.8` | `77.1` | `2208.8` *(clean)* | **`3.5%`** | `+2131.7` | Fix Qwen3-Omni Turn-2 empty text & over-notify precision (`fallback_reply_count=23`) |
| `loom-qwen3-omni-native` *(Stage-4 floor)* | AuT `3.1` + pf65 `8.7` + 1t `8.4` + Talker `0.8` + CP-15 `5.8` + C2W `1.9` | `28.8` | — | — | — | Wire Stage-4 Talker 20L + Code2Wav streaming into HTTP endpoint |
| **`loom-haru4b-duplex`** *(Phase C.2)* | LM `18.9` + MF `1.7` + Enc `1.8` + Dec `1.8` | `24.2` | **`64.9`** | **`37.3%`** | `+40.7` | Batched prompt prefill (`4.82 s → <200 ms`) + beat baseline `43.58 ms` WS RTT |
| `rocm-reference` *(cascaded, no TTS)* | Granite `4.3` + pf20 `2.2` + 6t `79.6` *(TTS excl.)* | `86.0` | `231.4` | **`37.2%`** | `+145.4` | Upstream `b1424` `-md` `GGML_ASSERT` crash (undrafted at `57–59 tok/s`) |
| `rocm-reference` *(audio, no TTS)* | Gemma4a `4.0` + pf125 `13.5` + 6t `79.6` *(TTS excl.)* | `97.1` | `360.6` | **`26.9%`** | `+263.5` | Audio encoder + `b1424` prefill (`184 ms` TTFT vs Loom `102 ms`) + `-md` crash |

With non-blocking Granite STT overlap and tool-call boundary TTS flushing now landed, **`~75–80%` of remaining post-VAD E2E TTFA (`~350–380 ms`) is Qwen3-TTS first-block synthesis/streaming plus first-clause buffering** (on top of the `470 ms` default VAD silence window).

---

## 3. Per-Component Roofline Deep-Dive (`gfx1151`, `85 W` Mode)

### 3.1 Isolated `google/gemma-4-E4B-it`: Loom (Coexistent, Drafted `d=3`) vs `llamacpp-rocm/b1424` (Exclusive, Undrafted)

| Metric | HW Floor / Ceiling | Loom *(coexistent)* | `llamacpp-rocm/b1424` *(exclusive)* | Loom vs `b1424` | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Decode `200 tok` | `75.4 tok/s` undrafted | **`98.28 tok/s`** | `57.07 tok/s` | **`1.72×` faster** | Loom drafted (`d=3`, `Q8_0` assistant); `b1424` `-md` + `mmproj-F16` aborts (`GGML_ASSERT`) |
| Prefill `~1k` (`1,030 tok`) | `9,237.5 tok/s @ 85 W` | `2434.4 tok/s` (`423.1 ms`) | **`2607.9 tok/s`** (`395.0 ms`) | `0.93×` | Loom `26.4%` vs `b1424` `28.2%` of 85 W ceiling |
| Vision `800×600` (`~241–242 tok`) | `12.76 ms` (encoder compute) | **`201.1 ms`** | `232.7 ms` prompt eval | **`1.16×` faster** | `mmproj-F16` (`366.3 MB` vision weights) |
| Audio `5 s` (`~110–117 tok`) | `4.03 ms` (encoder only) | **`74.9 ms`** | `146.1 ms` prompt eval | **`1.95×` faster** | Loom `gemma4a` `Q8_0` Conformer measured `8.18 ms` |

### 3.2 Component Roofline Floors

| Component | HW Roof Floor | Best Measured | Notes |
| --- | ---: | ---: | --- |
| **Granite-470M-TurboCTC** (`5 s`) | `4.28 ms` | `9.89 ms` kernel / `18.5 ms` HTTP | HTTP/WAV overhead adds `~8.6 ms` |
| **Gemma-4a Conformer** (`5 s`) | `4.03 ms` | `8.18 ms` | `49.2%` of roof |
| **Gemma-4 SigLIP Vision** (`800×600`) | `12.76 ms` | `201.1 ms` *(incl. LLM pf)* | Encoder + `242`-tok prefill |
| **Gemma-4-E4B LLM** (`d=3` drafted) | `75.4 tok/s` *(undrafted)* | **`98.28 tok/s`** | Exceeds undrafted BW roof via speculative drafting |
| **Qwen3-TTS-1.7B** (`base-q4-c16-p4`, `80 ms` frame) | `6.80 ms` (`11.76× RT`) | `~18.2 ms` (`4.2–4.8× RT` live) | `2`-frame first-block BW floor = `14.8 ms` |
| **Qwen3-Omni Thinker 48L MoE** (`Q4_K_M`) | `118.8 tok/s` / `7,482 pf1k` | `94.5 tok/s` / `3,400 pf2k` | `80%` decode BW efficiency isolated |
| **Qwen3-Omni AuT 32L** (`5 s`) | `3.12 ms` | integrated in `compact` pkg | `711 MB` `Q8_0` planar |
| **Qwen3-Omni Vision 27L** | `32.34 ms` | `~48.8 ms` | `66.3%` of roof |
| **Qwen3-Omni Talker 20L** (Stage 4) | `0.835 ms` | `1.67 ms` *(standalone)* | Not yet wired into HTTP |
| **Haru-4B** (`all_q8_32`, `133 ms` frame) | `24.19 ms` | `44.19 ms` step / `46.27 ms` RTT | `17/17` codec GPU parity PASS; baseline RTT was `43.58 ms` |

---

## 4. Intelligibility, Sidecar, Stability & Remaining Gaps

- **Round-Trip Spoken WER (Granite CTC on saved `24 kHz` WAVs, post-PR #1):**
  - `loom-gemma4-cascaded`: **`0.0000`** (`5/5` non-empty)
  - `loom-gemma4-audio`: **`0.0308`** (`5/5` non-empty, down **`-82.2%`** from `0.1735`)
  - `loom-qwen3-omni-hybrid`: **`0.0139`** (`4/4` non-empty)
  - `loom-haru4b-duplex`: **`15/20`** non-empty transcripts (up from `9/20`)
- **Haru Async Sidecar (`classify_sidecar_utterance`):** `3/10 N, 4/9 E` → **`10/10 N, 9/9 E`** (`17.8 ms` STT + `469.6 ms` LLM = `484.9 ms` p50 / `580.0 ms` p95).
- **Haru-4B Duplex Teardown & GPU Parity:** `SIGTERM` exit code fixed (`-11 SIGSEGV` → **`0`**); VibeVoice codec kernel suite verified on `gfx1151` (`17/17 PASS`, `POS_RC=0`, corrupted-reference negative control `NEG_RC=1`); instant barge-in ack (`0.19–0.24 ms`, `max_abs=0.0`); `all_finite=True`.
- **Bugs Fixed in PR #1 (`1d07e6f`):** `LoomOmniEngine` `self._llm_model_id` `404` bug, missing Step-2 Omni hooks, blocking Granite STT `gather`, bare `stay_silent` leaks, missed `"let the folks inside know"` verbal notification claims, and post-turn `CancelledError` rollback.
- **Open Residual Gaps:**
  1. `loom-qwen3-omni-hybrid` model still emits empty Turn-2 text (`fallback_reply_count=23`) and over-notifies (`8/10 N, 6/9 E`, `NAME_ONLY FAIL`, `2/3 NS FP`); Stage-4 HTTP native audio output is not yet wired (`has_audio_out=False`).
  2. `loom-haru4b-duplex` prefill stays at `4,822.3 ms` pending a batched `haru_lm_prefill_step` kernel; WS RTT (`46.27 ms`) ran `+2.69 ms` above baseline `commands.loom` (`43.58 ms`); spoken prosody remains uneven.
  3. Upstream `llamacpp-rocm/b1424` aborts with `GGML_ASSERT(ubatch->embd_state)` when pairing `-md` speculative drafting with `mmproj-F16.gguf`.

---

## 5. Methodology & Caveats

- All JSON values in [`e2e-voice-stacks-and-roofline.json`](e2e-voice-stacks-and-roofline.json) were aggregated programmatically from raw Halo evaluation outputs with private hostnames, usernames, local paths, custom voice persona names, and raw visitor transcripts stripped for public repository hygiene.
- `GTT (GB)` reflects steady-state post-run telemetry (`20.8 GB` is the fixed sidecars pool on the unified server prior to larger elastic models growing inside the pool; `6.2 GB` Haru exclusive; `29.7 GB` Qwen3-Omni 3-model exclusive; `7.0 GB` `rocm-reference` exclusive with `6` KFD queues vs Loom's `3` under `maximum_queue_count=1`).
- Raw `rocm-reference` timings omit live TTS synthesis; compare `LLM TTFT p50` and isolated `b1424` vs Loom timings directly rather than stubbed `E2E TTFA`.
