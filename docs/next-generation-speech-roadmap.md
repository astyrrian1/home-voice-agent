# Next-Generation Speech Roadmap (AMD Strix Halo `gfx1151` + HRX Loom)

This document captures the measured baseline of `home-voice-agent` on **AMD Strix Halo (`gfx1151`)** running **HRX Loom**, diagnoses the true remaining latency and capability bottlenecks beyond standalone STT/TTS, ranks candidate audio-native and full-duplex speech models against the hardware's memory-bandwidth envelope, and defines a phased promotion plan with mandatory quality gates.

> **Scope note:** All performance targets below are grounded in measured `gfx1151` hardware limits (`228 GB/s` streaming read) and checked-in benchmark reports ([`architecture.md`](architecture.md), [`benchmarks/e2e-voice-stacks-and-roofline.md`](benchmarks/e2e-voice-stacks-and-roofline.md), [`benchmarks/tts-and-turn-by-turn-qwen3-vs-kokoro.md`](benchmarks/tts-and-turn-by-turn-qwen3-vs-kokoro.md), [`benchmarks/kokoro-loom-vs-rocm-1to1.md`](benchmarks/kokoro-loom-vs-rocm-1to1.md), [`benchmarks/qwen3-tts-q4-vs-q8.md`](benchmarks/qwen3-tts-q4-vs-q8.md), [`benchmarks/gemma4a-audio-loom-eval.md`](benchmarks/gemma4a-audio-loom-eval.md), and [`benchmarks/e2e-loom-vs-legacy-power-modes.md`](benchmarks/e2e-loom-vs-legacy-power-modes.md)). Any future model or runtime swap must stage on sibling presets/ports and pass every quality gate in Section 4 before promotion.

---

## 1. Measured Strix Halo (`gfx1151`) + HRX Loom Baseline

### 1.1 Hardware & Runtime Envelope

| Parameter | Measured / Configured Value | Notes |
| :--- | :--- | :--- |
| **APU / GPU** | AMD Ryzen AI Max+ 395 (`gfx1151`) | 40 CUs, `wave32`, 32 MB MALL last-level cache |
| **Memory subsystem** | LPDDR5X-8000, 256-bit bus | **`228 GB/s` measured streaming read** (`256 GB/s` theoretical peak) |
| **Compute (dense FP16 WMMA)** | `43.8 TFLOP/s` @ 85 W BIOS balanced | `48.4 TFLOP/s` @ 123 W performance (`59 TFLOP/s` spec) |
| **Unified memory budget** | Up to `~96 GiB` VRAM / `128 GB` unified RAM | Shared between GPU, CPU, OS, and KV/audio buffers |
| **Loom SDK & runtime flags** | `hrx-loom 0.3.1.dev0` | `--pool_backing=fixed`, tuned `completion_spin_ns` (`2000000` on `:13320`, `1000000` on `:13321`), `--workers=8` |

### 1.2 Live `home-voice-agent` Baseline (Unified Topology, Post-PR #1 `1d07e6f`)

| Stage / Stack | Model / Configuration | Key Measured Metrics |
| :--- | :--- | :--- |
| **STT (sentinel & audit)** | `ibm-granite/granite-speech-5.0-470m-turboctc` | **`18.5–23.1 ms` p50** in unified live E2E (non-blocking background audit on `loom-gemma4-audio`; `1.4%` WER on studio corpus) |
| **Audio Encoder (`gemma4a`)** | 305M USM Conformer (`Q8_0` tiled planar, `311.6 MiB`) | **`8.183 ms`** 6-rep warm HAL `5 s` (`0 B` priv mem / `0` spills); **`74.9 ms`** vs `146.1 ms` (`1.95×` faster) HTTP 5s audio prompt eval vs `llamacpp-rocm/b1424` |
| **VLM** | `google/gemma-4-E4B-it` (`Q4_K_M` + `mmproj-F16` + `gemma4a` + `AtomicChat` `Q8_0` drafter, `draft_depth=3`) | **`98.28 tok/s`** isolated decode vs `57.07 tok/s` undrafted `llamacpp-rocm/b1424` (**`1.72×`**; `b1424` `-md` aborts with `GGML_ASSERT`), **`201.1 ms`** vs `232.7 ms` vision `800×600` (**`1.16×`**), `102.2 ms` audio-native / `72.4 ms` cascaded live TTFT |
| **TTS (expressive)** | `Qwen/Qwen3-TTS-12Hz-1.7B` (`base-q4-c16-p4`) | **`4.2–4.8× RT`** in live unified E2E (`5.32–5.52×` solo), `clip=0`, **`0.0000` cascaded / `0.0308` audio-native** round-trip WER |
| **TTS (ultra-fast)** | `Kokoro-82M` (`kokoro-tts-loom` `snake` packed BF16) | **`66.4 ms`** TTFA, **`83.9 ms`** total, **`55.3–58.3× RT`** |
| **End-to-end (`loom-gemma4-audio`, prod)** | Unified single-KFD (`n=20` clean+noisy, PR #1 `1d07e6f`) | **`492.9 ms` p50** excl. VAD (**`962.9 ms`** incl. `470 ms` VAD; `538.0` clean / **`469.4` noisy**), **`731.2 ms`** clean notify (`-239.0 ms`), **`1,219.8 ms`** clean total turn, **`10/10 N, 9/9 E`** (both), `0` leaks, **`0.0308` RT WER** |
| **End-to-end (`loom-gemma4-cascaded`)** | Unified single-KFD (`n=20` clean+noisy, PR #1 `1d07e6f`) | **`464.6 ms` p50** excl. VAD (`450.4` clean / `453.4` noisy; `920.4 ms` clean incl. VAD), **`10/10 N, 9/9 E`** (both), `0` leaks, `DRIFT_STEER 2/2`, **`0.0000` RT WER** |

*(Note: For controlled cross-runtime historical comparisons including `Kokoro-82M` vs. `Qwen3-TTS-0.6B` and `55 W / 85 W / 120 W` power-mode sweeps, see [`benchmarks/tts-and-turn-by-turn-qwen3-vs-kokoro.md`](benchmarks/tts-and-turn-by-turn-qwen3-vs-kokoro.md) and [`benchmarks/e2e-loom-vs-legacy-power-modes.md`](benchmarks/e2e-loom-vs-legacy-power-modes.md).)*

### 1.3 Real-Time Bandwidth Math on Strix Halo

Continuous full-duplex speech models operate on fixed audio frame ticks—typically **7.5 Hz (`133 ms/frame`)** or **12.5 Hz (`80 ms/frame`)**. Because autoregressive decoding is overwhelmingly memory-bandwidth-bound at batch size 1, every frame's backbone step must leave headroom for audio tokenizers, vocoding, KV-cache reads, and concurrent requests.

Targeting a **backbone step budget of `≤ 25–40 ms`** on `228 GB/s` measured streaming read bandwidth yields:

| Step Budget | Theoretical Bytes Read (`228 GB/s`) | Practical Active Weight Budget (accounting for KV/activations) | Viable Quantized Parameter Class |
| ---: | ---: | ---: | :--- |
| `≤ 25 ms` | `~5.7 GB` | **`≤ ~4 GB`** | Dense `≤ ~6–8B` (`Q4_K_M`) or MoE `≤ 3–4B` active |
| `≤ 40 ms` | `~9.1 GB` | **`≤ ~6 GB`** | Dense `≤ ~8–9B` (`Q4_K_M`) or MoE `≤ 4B` active |

**Key sizing rule:** Any candidate model exceeding **`~4–6 GB` of active weights read per decode step** cannot reliably sustain low-latency real-time streaming alongside audio encoding/decoding and vision prefill on Strix Halo's `228 GB/s` bus—regardless of how large the `96–128 GB` unified RAM pool is.

---

## 2. True Remaining Bottlenecks (Beyond Standalone STT/TTS)

With STT down to `~23–28 ms`, warm-KV VLM TTFT at `39–57 ms`, and first-chunk TTS at `66–82 ms`, **raw standalone STT and TTS throughput are no longer the primary limits.** Three structural bottlenecks now dominate perceived responsiveness and intelligence:

1. **VAD / End-of-Utterance (EOU) silence wall (`470 ms` default `END_SILENCE_MS`, tunable `230–420 ms`) + loss of acoustic prosody and hazards:**
   - Waiting for trailing silence to declare end-of-speech (`END_SILENCE_MS`, default `470 ms` in `settings.py`; benchmarked down to `320 ms` in prior reports) now consumes **more wall-clock time than the entire GPU inference pipeline combined (`239.7 ms` p50 post-VAD)**.
   - Flattening outdoor porch audio into CTC text discards **prosody, urgency, panic, whispering, sarcasm, knocking, dog barking, sirens, glass breaking, and overlapping speakers** before the VLM ever reasons about the turn.
2. **Cross-server LPDDR5X (`228 GB/s`) memory-bus contention:**
   - Even with abundant unified RAM and GPU compute, separate concurrent Loom servers compete directly for the same `228 GB/s` LPDDR5X bus.
   - During overlapping clause-2+ generation on short doorbell burst turns, concurrent `Qwen3-TTS-12Hz-1.7B` (`base-q8`) streaming slows `gemma-4-E4B-it` decode from **`98.7–99.2 tok/s` isolated down to `35–42 tok/s`** (`~2.4–2.8×` drop); in the controlled sustained 93-token prose ABBA test ([`benchmarks/qwen3-tts-q4-vs-q8.md`](benchmarks/qwen3-tts-q4-vs-q8.md)), `gemma-4-E4B-it` drops from **`49.14 tok/s` isolated to `22.14 tok/s` (`base-q8`)** and recovers only to **`24.97 tok/s` (`base-q4`)**, showing Code2Wav F32, Code Predictor Q8, and GFX queue scheduling dominate the remaining contention.
3. **Next-gen model & TTS first-block gaps (serving ABIs are now implemented):**
   - `loom-serve` now supports both **`input_audio`** (Gemma-4-E4B native audio) and bidirectional WebSocket **`/v1/realtime`** (`haru-4b-rt`).
   - With non-blocking Granite STT overlap and tool-call boundary TTS flushing now landed (PR #1 `1d07e6f`), **`~75–80%` of remaining post-VAD E2E TTFA (`~350–380 ms`) is Qwen3-TTS first-block synthesis/streaming + first-clause wait**.
   - **Haru-4B** still takes **`4.82 s`** for serial 173-token prompt prefill and needs cleaner spoken prosody; **Qwen3-Omni-30B-A3B** still emits empty Turn-2 replies (`fallback_reply_count=23`), over-notifies on ambient/name-only audio, and has not yet wired Stage-4 Talker/Code2Wav audio output into HTTP.

---

## 3. Ranked Model Viability Matrix (Strix Halo + HRX Loom)

### 3.1 Candidate Rankings

| Rank | Model / Stack | License | Modality / Architecture | Est. Active Footprint | Projected Strix Halo Speed | Vision | Native Tools | Primary Fit & Verdict |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **1** | **`google/gemma-4-E4B-it` Native 305M USM Conformer (`gemma4a`)** | Gemma terms | 12L Conformer, 128-bin log-mel @ 16 kHz, 25 audio tok/s | **`+~0.6 GB` FP16** on resident VLM | `< 25–40 ms` per 2–5 s clip; VLM stays `~99 tok/s` | Yes | Yes | **Immediate Phase 1 winner.** Adds prosody + environmental audio directly to the existing VLM + tool loop; keep Granite CTC for perimeter sentinel & verbatim audit logs. |
| **2** | **`higurashi-ai/Haru-4B`** | Apache-2.0 | `Qwen3.5-4B` hybrid Gated DeltaNet + VibeVoice causal 24 kHz tokenizer + 4L 1-step MeanFlow MLP | `~10.5 GB` BF16 / **`~3.5 GB` Q4** | **`~13 ms/frame` (`10× RT` @ 7.5 Hz)** | No | No (alone) | **#1 pure full-duplex S2S & indoor/mobile target.** Reuses `Qwen3.5-4B` backbone already in `loom-fun`; MeanFlow MLP mirrors `kyutai/pocket-tts`. Blind and lacks native doorbell tools standalone. |
| **3** | **`openbmb/MiniCPM-o-4_5`** | Model license* | ~9B: `Qwen3-8B` + `SigLIP2` + `Whisper-medium` + `CosyVoice2` | **`~6–7 GB` Q4** | **`~30–35 tok/s`** | Yes | Partial (eval req.) | **#1 single-model full-duplex vision+audio+speech doorbell contender.** Official `openbmb/MiniCPM-o-4_5-gguf` oracle exists; must pass strict privacy/tool-gating evals before adoption. |
| **4** | **`Qwen/Qwen3-Omni-30B-A3B-Instruct`** | Apache-2.0 | MoE 30B-A3B Thinker + Talker + AuT encoder + 12 Hz Code2Wav | `~22 GB` Q4 total / **`3.3B` active** | **`~65–85 tok/s`** | Yes | Yes | **Best 128 GB flagship half-duplex omni.** Compounds directly on `qwen3-tts-loom` + `qwen3moe` starter; half-duplex matches noisy outdoor doorbell acoustics. |
| **5** | **`inclusionAI/LLaDA3.0-Live`** | Model license* | 7.9B-A1.3B MoE full-duplex + async background delegation | **`~5 GB` Q4** (`1.3B` active) | **`~7–10 ms/frame` (`>8× RT`)** | No | Async delegation | **Interesting indoor R&D.** Very fast active footprint, but CN/EN focus, no vision, and requires net-new block-diffusion MoE + custom Talker stacks. |
| **6** | **`LiquidAI/LFM3-Omni-2B`** | Model license* | 2B tri-hybrid + causal LFM audio + vision + `LiquidCodec` | **`~2 GB` Q4** | Very high (`>>10× RT`) | Yes | Weak | **Low-priority edge fallback.** Official GGUF/`llama.cpp` oracle and existing `lfm3` Loom card, but 2B reasoning is too weak for strict doorbell privacy/tool-gating. |
| **7** | **Standalone ASR alternatives** (`mistralai/Voxtral-Mini-4B-Realtime-2602`, `Qwen/Qwen3-ASR-1.7B`) | Apache-2.0 | Streaming / encoder-decoder ASR | `~2–4 GB` Q4/BF16 | `~70–140 ms` (`3–5×` slower than Granite) | No | N/A | **Conditional fallback only.** `granite-speech-5.0-470m-turboctc` (`22.8–28 ms`) is already `3–5×` faster; adopt only if real outdoor evals expose Granite WER gaps on noisy or multilingual speech. |
| **8** | **Skip / Not Viable on Strix Halo:** `nvidia/personaplex-7b-v1`, `nvidia/NVIDIA-NemotronLabs-VoiceChat-11B`, `RightNowAI/duplex-v0` | Gated / OpenMDW 1.1 / Mixed | See technical notes below | `>14–19 GB` active / BF16 | `< 1× RT` or `>75 ms/frame` | No | No / Limited | **Do not port.** Exceeds practical Strix Halo bandwidth margin, lacks vision/tools, or carries excessive net-new stack/licensing cost. |

*\*Verify exact commercial/redistribution license terms on the upstream model card before any public distribution or deployment.*

### 3.2 Technical Notes by Rank

- **Rank 1 — `google/gemma-4-E4B-it` Native 305M USM Conformer (`gemma4a`):**
  The audio encoder is a 12-layer Conformer consuming 128-bin log-mel spectrograms at 16 kHz and emitting 25 audio tokens/s—adding only `~0.6 GB` in FP16 to the already-resident `gemma-4-E4B-it` VLM. This unlocks **direct audio + vision → text + native tool calls** in a single KV-cached forward pass (capturing urgency, tone, knocking, and non-speech cues). Keeping `granite-speech-5.0-470m-turboctc` alongside preserves an ultra-cheap perimeter speech sentinel and verbatim audit transcripts for mobile notifications.
- **Rank 2 — `higurashi-ai/Haru-4B`:**
  Apache-2.0 licensed, built on a `Qwen3.5-4B` hybrid Gated DeltaNet backbone already represented in `loom-fun`. Uses a 7.5 Hz (`133 ms`) frame rate, the VibeVoice causal 24 kHz continuous audio tokenizer, and a 4-layer 1-step MeanFlow MLP speech head mirroring `kyutai/pocket-tts`. At `~3.5 GB` Q4 (`~10.5 GB` BF16), projected frame latency is **`~13 ms/frame` (`10× RT`)**, leaving huge headroom on `228 GB/s`. Best suited for clean indoor/mobile full-duplex voice rather than an unassisted outdoor doorbell (no vision, no native tool loop standalone).
- **Rank 3 — `openbmb/MiniCPM-o-4_5`:**
  Combines `Qwen3-8B`, `SigLIP2`, `Whisper-medium`, and `CosyVoice2` (`~9B` total) into one full-duplex vision + audio + speech architecture. An official `openbmb/MiniCPM-o-4_5-gguf` reference oracle dramatically lowers porting risk. At `~6–7 GB` Q4 it projects to `~30–35 tok/s`—workable, though right at the upper bandwidth budget. Must pass strict prompt-injection, privacy, and tool-gating evaluations before replacing a decoupled VLM doorbell stack.
- **Rank 4 — `Qwen/Qwen3-Omni-30B-A3B-Instruct`:**
  Apache-2.0 MoE architecture (`30B` total / `3.3B` active) with Thinker + Talker, AuT audio encoder, and 12 Hz Code2Wav vocoder. Fits comfortably inside Strix Halo's `96–128 GB` unified RAM at `~22 GB` Q4 while keeping active reads per token low enough for **`~65–85 tok/s`**. Reuses substantial engineering from `qwen3-tts-loom` and the `qwen3moe` starter, and its half-duplex turn model is actually a strength on noisy outdoor porch mics.
- **Rank 5 — `inclusionAI/LLaDA3.0-Live`:**
  `7.9B-A1.3B` MoE full-duplex speech model with async background task delegation (`~5 GB` Q4 → `~7–10 ms/frame`, `>8× RT`). High compute efficiency, but CN/EN primary focus, no vision encoder, and requires porting both a net-new block-diffusion MoE backbone and a custom Talker.
- **Rank 6 — `LiquidAI/LFM3-Omni-2B`:**
  Compact 2B tri-hybrid with causal LFM audio, vision, and `LiquidCodec` (`~2 GB` Q4), backed by an official GGUF/`llama.cpp` oracle and existing `lfm3` Loom card. Despite fast inference, 2B capacity is insufficient for strict front-door privacy boundaries, prompt-injection resistance, and reliable multi-step tool gating.
- **Rank 7 — Standalone ASR Alternatives:**
  Both `mistralai/Voxtral-Mini-4B-Realtime-2602` (Apache-2.0) and `Qwen/Qwen3-ASR-1.7B` (Apache-2.0) are strong multilingual/noisy-condition recognizers, but run `3–5×` slower than `22.8–28 ms` Granite CTC. Keep as drop-in insurance only if real outdoor audio evals expose WER regressions in noisy wind, rain, or non-English visitor speech.
- **Rank 8 — Skip / Not Viable on Strix Halo:**
  - `nvidia/personaplex-7b-v1`: gated license, English-only, no vision or tool calling, `>75 ms` step latency in BF16.
  - `nvidia/NVIDIA-NemotronLabs-VoiceChat-11B`: OpenMDW 1.1 license, no vision, requires **four net-new stacks** (Mamba-2 + FastConformer + EAR-TTS + RVQ), and sits with very tight Q4 bandwidth margin.
  - `RightNowAI/duplex-v0`: built on dense `Step-Audio-R1.1` `33.5B` (`~19 GB` Q4 → **`~10–12 tok/s`**, `< 1× RT` on Strix Halo's `228 GB/s` bus).

### 3.3 Deployment Architecture Comparison

| Dimension | Doorbell / Outdoor Concierge | Indoor / Mobile Full-Duplex Voice |
| :--- | :--- | :--- |
| **Visual grounding** | **Required** (packages, visitors, uniforms, hazards) | Optional / usually not needed |
| **Acoustic environment** | Noisy (wind, rain, traffic, echoey speakerphone) | Clean (close-talk mic / controlled room) |
| **Turn-taking model** | **Half-duplex default** + AEC barge-in (prevents false triggers) | **True full-duplex** (zero-VAD interruption, natural backchanneling) |
| **Privacy & tool discipline** | **Strict** (untrusted input, zero lock/alarm surface, deterministic tools) | Flexible + async background tool delegation |
| **Transcript auditability** | **Required** (verbatim mobile notification logs) | Optional / convenience summary |
| **Recommended stack** | Phase 1: `gemma-4-E4B-it` (+ `gemma4a`) + Granite CTC shadow + Q4 `Qwen3-TTS-1.7B` / `Kokoro-82M`; Phase 2: `MiniCPM-o-4_5` or `Qwen3-Omni-30B-A3B` | Phase 2A: `Haru-4B` (`realtime`/`duplex` WebSocket ABI) |

---

## 4. Phased Execution Roadmap & Mandatory Quality Promotion Gates

> [!IMPORTANT]
> **Mandatory Promotion Rule:** No model, quantization, audio-encoder path, or serving ABI change may replace production traffic until it clears **all** quality and parity gates for its phase. All experimental work must run on **sibling presets and staging ports**, preserving **instant one-flag rollback** to the verified baseline.

### Phase 0 — Quick Free Win: Quantize `qwen3-tts-loom` 1.7B Talker (`base-q8` → 4-bit) — **DONE & LIVE**

**Status:** Exceeded and promoted live on `:13320` (`base-q4-c16-p4`, `astyrrian1/qwen3-tts-loom` `main` @ `e6af3cc` / `perf/predictor-q4` @ `fd0fb3b`: Q4 Talker + FP16 Code2Wav + Q4 Code Predictor 5L, `-756.2 MiB` vs `base-q8`, `0.0000` canon WER, `0.0319` real WER, `69.45 tok/s` conc Gemma decode, `+85.3 ms` min margin, `clip=0`).

**Goal:** Relieve LPDDR5X (`228 GB/s`) memory-bus contention during overlapping clause-2+ streaming so `gemma-4-E4B-it` recovers decode speed toward its isolated ceiling (`98.7–99.2 tok/s` short burst doorbell turns; `49.14 tok/s` sustained 93-token prose ABBA).

- **Scope:** Quantize `qwen3-tts-loom` 1.7B Talker linear weights from `base-q8` to **4-bit** (`Q4_1-32`). Keep **`Code2Wav` vocoder (`F32`), embeddings/norms (`BF16`), `codec_head`, and 5L Code Predictor (`Q8-32`)** unquantized to preserve waveform fidelity and prosody. See [`benchmarks/qwen3-tts-q4-vs-q8.md`](benchmarks/qwen3-tts-q4-vs-q8.md) for measured results.
- **Mandatory Quality & Promotion Gates:**
  1. `loom-test` kernel parity passes (`q4_test.loom` + `q8_test.loom`) against NumPy dequantization reference.
  2. **`0%` WER regression** on Granite STT round-trip intelligibility eval set (canonical **and** real-corpus replies).
  3. **Real-corpus acoustic fidelity:** DTW-aligned MCD, F0 RMSE, log-mel cosine, **`0` clipping / dropout artifacts**, and **`|duration delta| ≤ ±10%`** across canonical + real-corpus phrases.
  4. **Short-prompt latency:** No `tokens < 16` prefill TTFA regression vs. `base-q8` (`≤ ~120 ms` warmed).
  5. **`min_buffer_margin > 0 ms`** at **`hold=0 ms`** (sustained real-time headroom without pre-buffering delay).
  6. Interleaved **ABBA end-to-end benchmark** confirming:
     - Measured `gemma-4-E4B-it` decode `tok/s` recovery during concurrent TTS streaming.
     - **`0` privacy/prompt leaks**, **`9/9` `notify_occupants`**, **`6/6` `end_session`**, **`3/3` barge-in**.

### Phase 1 — Immediate Doorbell + Perimeter Upgrade: Native `gemma4a` Audio Encoder — **DONE & LIVE**

**Status:** Live on `:13321` (`astyrrian1/gemma4-e4b-audio-loom` `main` @ `30ee043`, `8.183 ms` 5 s HAL, `3.79×` vs ROCm `b1328`) and `:8189` (`home-voice-agent`, `LOOM_AUDIO_INPUT_ENABLED=true`, `LOOM_AUDIO_TRIM_SILENCE=true`, `262.18 ms` post-VAD E2E, `40/40` Suite 4 incl. `urgent: true`, `0` leaks). OpenAI `input_audio` WAV ingest lives on fork branch `astyrrian1/hrx-system` `feat/text-input-audio` @ `62e48d80` (no upstream PR yet). On `END_SILENCE_MS` / `speculative_eou` replay across 25 clips, every setting `< 470 ms` or `spec ≤ 240 ms` introduced `≥ 1` premature mid-sentence split on `fast_amazon_drop` (`"Amazon delivery here."` → pause), so `END_SILENCE_MS=470` / `SPECULATIVE_EOU_ENABLED=false` remain the safe live defaults.

**Goal:** Eliminate the flat-CTC prosody/hazard blind spot on the front porch while keeping the battle-tested `gemma-4-E4B-it` KV-cache, vision, and tool-calling architecture intact.

- **Scope:**
  1. **HRX Loom kernel port:** Compile `google/gemma-4-E4B-it`'s 305M USM Conformer (`gemma4a`) into `audio_gemma4a.loom`.
  2. **Reference parity check:** Cross-check against `llama-server --mmproj --audio` reference evaluation on identical porch audio clips.
  3. **Upstream ABI:** Upstream `"type": "input_audio"` content-part support into `ROCm/hrx-system`'s `text` service ABI.
  4. **Opt-in client wiring:** Add **`LOOM_AUDIO_INPUT_ENABLED=false`** (default off) in `home-voice-agent`, keeping **`granite-speech-5.0-470m-turboctc`** active as shadow transcript generator, perimeter speech sentinel, and automatic fallback.
- **Mandatory Quality & Promotion Gates:**
  1. **`≥ 0.999` per-row cosine similarity** of `audio_gemma4a.loom` embeddings vs. reference implementation.
  2. **`< 25–40 ms`** encoder latency for 2–5 s audio clips on `gfx1151`.
  3. Clean `input_audio` + `image_url` + warm-KV checkpoint coexistence with zero regression in tool-calling accuracy (`notify_occupants`, `end_session`, `stay_silent`).
  4. Shadow-mode A/B verifying prosody/hazard cues improve triage with **`0` extra false notifications or privacy leaks** before flipping `LOOM_AUDIO_INPUT_ENABLED=true`.

### Phase 2 — Next-Gen Full-Duplex & Flagship Omni

Run as parallel, independently gated sibling lanes once Phases 0–1 stabilize:

| Lane | Target Model | Status | Engineering Reuse | Strategic Deliverable | Key Promotion Gates |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Path 2A** (Indoor / Mobile S2S) | **`higurashi-ai/Haru-4B`** | **Experimental (Phase C.2 verified)** | `unsloth-Qwen3.5-4B-loom` hybrid DeltaNet + VibeVoice causal ConvNet + 1-step MeanFlow MLP + structured async sidecar | **`64.9 ms`** post-speech TTFA, **`0.19–0.24 ms`** barge-in (`max_abs=0.0`), `44.19 ms` step / `46.27 ms` RTT (`2.88× RT`), `SIGTERM rc=0`, `17/17` codec GPU parity PASS, `15/20` spoke; async sidecar **`10/10 N, 9/9 E`** (`484.9 ms` p50) | Batched prompt prefill (`4,822 ms → <200 ms`), beat baseline `43.58 ms` WS RTT, cleaner prosody/MOS vs. `Qwen3-TTS` |
| **Path 2B** (Unified Full-Duplex Doorbell) | **`openbmb/MiniCPM-o-4_5`** | **Not started** | Official `openbmb/MiniCPM-o-4_5-gguf` oracle (`Qwen3-8B` + `SigLIP2` + `Whisper-medium` + `CosyVoice2`) | Single-model end-to-end vision + audio + speech doorbell candidate | `≥ 30 tok/s` sustained, `0` leaks, `9/9` notify / `6/6` end / `3/3` barge-in, noisy outdoor WER/echo resilience vs. Phase 1 |
| **Path 2C** (128 GB Flagship Half-Duplex Omni) | **`Qwen/Qwen3-Omni-30B-A3B-Instruct`** | **Experimental (not prod-ready)** | `qwen3-tts-loom` + `gemma4-e4b-audio-loom` + `qwen3moe` (`3.3B` active MoE) | Isolated Thinker: **`94.5 tok/s` decode, `3,400 tok/s` pf2k** (`compact` preset); E2E hybrid: `0` 404s / `0/10` empty clean replies, **but** `2,208.8 ms` clean TTFA, `8/10 N, 6/9 E`, `NAME_ONLY FAIL`, `2/3 NS FP`, `23` Turn-2 fallbacks; HTTP audio-out not wired (`has_audio_out=False`) | Fix Turn-2 empty text & over-notify precision, wire Stage-4 Talker/Code2Wav HTTP streaming, match Phase 1 latency & accuracy |
