# Qwen3-TTS-12Hz 1.7B Talker: Planar `Q4_1-32` vs `Q8-32` Evaluation

<!-- benchmark-meta
benchmark_id: qwen3-tts-q4-vs-q8
status: historical-study
generated_at: 2026-12-31
hardware: AMD Strix Halo (gfx1151, 128 GB unified RAM)
runtime_invariant: single-KFD loom-serve-unified (maximum_queue_count=1)
raw_json: none
harness: external-qwen3-tts-loom-eval
-->

Status: **Promoted to live `:13320` (`base-q4`)** after listening review of paired real-corpus WAVs. Historical evaluation gate notes are preserved below; rollback is a one-line preset revert (`base-q4` → `base-q8`) in the speech deployment manifest followed by restarting `halo-loom-serve.service`.

## Scope & Method

- **Hardware:** Single-node Strix Halo APU (`gfx1151`, unified LPDDR5X memory bus).
- **Baseline (live):** `Qwen3-TTS-12Hz-1.7B-Base` preset `base-q8` (`tts.weight_quant = 1`, Talker 28L + Code Predictor 5L + `codec_head` in planar `Q8-32`, Code2Wav vocoder `F32`, embeddings/norms `BF16`).
- **Candidate (staging, isolated git worktree):** preset `base-q4` (`tts.weight_quant = 2`):
  - Talker 28L linears quantized at load time to planar **`Q4_1-32`** (`[Rows, Cols/8] u32` packed 4-bit nibbles + `[Rows, Cols/32] f16` scale + `[Rows, Cols/32] f16` min = `20 B / 32 weights = 5/16 BF16`, `-41.2%` vs `34 B / 32 weights` in `Q8-32`).
  - Code Predictor 5L, `small_to_mtp_projection`, and `codec_head` remain **`Q8-32`**.
  - Speech tokenizer / Code2Wav vocoder remains **`F32`**; embeddings, norms, and speaker encoder remain **`BF16`**.
  - Single-TU `commands_q4.cxx` + `#ifndef QWEN_TTS_OMIT_Q8_TALKER` guard keeps `programs.source` (`base-q8`, `custom-q8`, `0.6B`, `BF16`) untouched and stays below Loom's `UINT16_MAX` C++ importer layout-encoding ID limit.
- **Weight SQNR (measured on real 1.7B checkpoint matrices):**
  - `q_proj [2048,2048]`: Q8 `45.2 dB` | Q4_0 `21.1 dB` (cos `0.99639`) | **`Q4_1` `22.0 dB` (cos `0.99701`)**
  - `o_proj [2048,2048]`: Q8 `45.3 dB` | Q4_0 `21.2 dB` (cos `0.99642`) | **`Q4_1` `22.1 dB` (cos `0.99701`)**
  - `gate_proj [6144,2048]`: Q8 `45.2 dB` | Q4_0 `21.1 dB` (cos `0.99671`) | **`Q4_1` `22.0 dB` (cos `0.99730`)**
  - `down_proj [2048,6144]`: Q8 `44.9–45.1 dB` | Q4_0 `20.8–21.0 dB` (cos `0.99652`) | **`Q4_1` `21.8–21.9 dB` (cos `0.99717`)**
- **Loom Kernel Unit Tests (`amdgpu://0`):**
  - `q4_test.loom`: **PASS 3/3** (edge cases zero/const/tiny/large, Talker M=1 decode + fused norm/QKV/residual_sq, WMMA f16 prefill + fused Gate+Up+SwiGLU odd tail `M=37`).
  - `q8_test.loom`: **PASS 5/5** (zero regressions).

## Headline Metrics

| Metric | `base-q8` | `base-q4` | Delta |
| --- | ---: | ---: | ---: |
| Preset `weights_bytes` | `3,107,295,364 B` (`2.89 GiB`) | `2,490,732,676 B` (`2.32 GiB`) | **`-588.0 MiB` (`-616.6 MB`, `-19.8%`)** |
| Serial TTFA median (11 canonical phrases) | `75.3 ms` | **`65.4 ms`** | **`-9.9 ms` (`-13.1%`)** |
| Serial RTF median (11 canonical phrases) | `4.42× RT` | **`5.00× RT`** | **`+13.1%`** |
| Min zero-hold buffer margin | `+87.4 ms` | **`+93.4 ms`** | **`+6.0 ms`** |
| Granite STT round-trip WER mean (canonical) | `0.0130` (`I am`→`I'm` on `db_06`) | **`0.0130`** (identical!) | **`0.000` regression** |
| Log-mel spectral cosine (canonical mean / min) | baseline | **`0.9973` / `0.9944`** | high timbre fidelity |
| Clipping samples (`|x| >= 0.999`) | `0` | **`0`** | clean |
| Internal 40 ms quiet frames (`< 1e-4` RMS, 11 canonical phrases) | `19` | **`12`** | natural pauses only |
| `cad_tiny` (`tokens < 16`, warmed 3 reps) — before fix | `116.4–120.4 ms` | `719.8–727.6 ms` | regression (scalar fallback) |
| `cad_tiny` (`tokens < 16`, warmed 3 reps) — **after `q4.cxx` WG-reduce fix** | `118.2–119.2 ms` (`3.52–3.54×`) | **`113.3–115.5 ms` (`3.96–3.98×`)** | **PASS (`-3.7 ms`, `+12.4%` RTF)** |
| Max `|duration delta|` vs `base-q8` (canonical / real corpus) | — | **`19.0%` / `19.4%`** | **FAIL (> ±10% gate)** |

## Per-Phrase Quality & Cadence (Serial, No Overlap)

| Phrase | `Q8` TTFA (ms) | `Q4` TTFA (ms) | `Q8` RTF | `Q4` RTF | `Q8`→`Q4` Dur (ms) | Dur Δ | Mel cos | `Q8`→`Q4` WER | `Q4` clip/quiet |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `db_01_greeting` | 74.4 | 64.3 | 4.43× | 4.99× | 5040 → 4080 | -19.0% | 0.9976 | 0.000 → 0.000 | 0 / 0 |
| `db_02_parcel` | 74.7 | 65.4 | 4.11× | 5.03× | 4400 → 4560 | +3.6% | 0.9980 | 0.000 → 0.000 | 0 / 7 |
| `db_03_signature` | 74.4 | 62.3 | 4.48× | 5.12× | 4880 → 4560 | -6.6% | 0.9988 | 0.000 → 0.000 | 0 / 0 |
| `db_04_solicitor` | 75.3 | 65.7 | 4.42× | 5.06× | 5360 → 5760 | +7.5% | 0.9992 | 0.000 → 0.000 | 0 / 0 |
| `db_05_followup` | 74.0 | 64.4 | 4.43× | 4.94× | 4560 → 3760 | -17.5% | 0.9970 | 0.000 → 0.000 | 0 / 0 |
| `db_06_emergency` | 75.4 | 66.7 | 4.39× | 5.00× | 5120 → 4560 | -10.9% | 0.9944 | 0.143 → 0.143 | 0 / 0 |
| `db_07_checkin` | 75.1 | 65.0 | 4.45× | 5.02× | 5760 → 5280 | -8.3% | 0.9972 | 0.000 → 0.000 | 0 / 0 |
| `db_08_goodbye` | 76.4 | 65.1 | 4.12× | 4.99× | 5120 → 5280 | +3.1% | 0.9978 | 0.000 → 0.000 | 0 / 0 |
| `cad_tiny` (warmed) | 116.5 | 725.4 | 3.57× | 1.59× | 1440 → 1600 | +11.1% | 0.9944 | 0.000 → 0.000 | 0 / 1 |
| `cad_med` | 87.7 | 68.2 | 4.38× | 4.99× | 5040 → 4400 | -12.7% | 0.9977 | 0.000 → 0.000 | 0 / 1 |
| `cad_long` | 79.8 | 69.4 | 4.47× | 5.08× | 12240 → 11680 | -4.6% | 0.9986 | 0.000 → 0.000 | 0 / 3 |

Note: `db_06_emergency` transcribed identically in meaning on both models (`"Whoa, thanks for flagging that water leak. I'm alerting the house right now."` vs reference `"I am"`). Repeated `db_01_greeting` calls were deterministic (`[5040, 5040, 5040] ms` on Q8 vs `[4080, 4080, 4080] ms` on Q4).

## Real-Corpus Speech Quality Evaluation (`n=20` Production Replies)

After fixing `linear_q4_body` and `linear_q4_gateup_swiglu_prefill_fb_body` to use cooperative workgroup reductions matching `linear_q8_body`, we evaluated **20 stratified, deduplicated real doorbell replies (`276` total words)** sampled from production logs (private audio/transcripts kept strictly local, anonymized aggregate metrics below) plus `cad_tiny` (`3` warmed reps). Both `base-q8` and `base-q4` used the identical live reference voice clone and were scored with the `mfcc` cepstral path from `evaluate_speech.py` (`pysptk` not installed on host; `q8 == q8` self-check verified `5.2e-7 dB` MCD and `0.0 Hz` F0 RMSE).

| Bucket | `n` | Words | `Q8`→`Q4` TTFA med (ms) | `Q8`→`Q4` RTF med | `Q8`→`Q4` Round-trip WER | `Q4 vs Q8` STT Diff | Mel cos (mean) | `|Δdur| > 10%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short (`≤5w`) | 5 | 22 | `75.0 → 67.9` | `3.89× → 4.42×` | `2/22 (9.09%) → 2/22 (9.09%)` | `0/22 (0.00%)` | `0.9718` | `4/5` |
| Medium (`6–15w`) | 8 | 86 | `74.6 → 66.8` | `4.39× → 4.91×` | `4/86 (4.65%) → 4/86 (4.65%)` | `0/86 (0.00%)` | `0.9810` | `2/8` |
| Long (`≥16w`) | 7 | 168 | `77.8 → 68.1` | `4.42× → 5.02×` | `4/168 (2.38%) → 0/168 (0.00%)` | `4/168 (2.38%)` | `0.9884` | `2/7` |
| **All real replies** | **20** | **276** | **`76.4 → 67.5` (`-11.7%`)** | **`4.40× → 4.92×` (`+11.9%`)** | **`10/276 (3.62%) → 6/276 (2.17%)`** | **`4/276 (1.45%)`** | **`0.9813` (min `0.9301`)** | **`8/20` (max `19.4%`)** |

- **Audio health (real corpus):** `0` clipped samples on both `base-q8` and `base-q4`; internal `40 ms` quiet frames (`< 1e-4` RMS) dropped from **`70` (`Q8`) → `26` (`Q4`)** (one long reply dropped from `17` quiet frames and `4` STT edits on `Q8` to `1` quiet frame and `0` STT edits on `Q4`). Transcripts agreed word-for-word on **19/20** real replies (and `cad_tiny` scored `0/3` WER on both).
- **Why DTW frame-aligned MCD/F0 are high for autoregressive TTS:** Unlike deterministic vocoder parity checks (e.g., Kokoro PyTorch vs. Loom, `≤ 2 dB` MCD), Qwen3-TTS is an autoregressive discrete-token LLM. Even minor weight quantization shifts discrete codec-token trajectories (speaking rate, pitch contour, and pause placement). Consequently, DTW-aligned `mfcc` MCD (`33.75 dB` median on real corpus; `34.63 dB` on canonical `db_01`) and YIN F0 RMSE (`85.6 Hz` median; `73.8 Hz` on `db_01`) behave like two independent prosodic takes of the same speaker, while global log-mel spectral cosine stays high (`0.9813` real mean, `0.9973` canonical mean) and round-trip intelligibility improves (`3.62% → 2.17%`).

## Concurrent `gemma-4-E4B-it` + TTS Contention (Interleaved ABBA)

Sustained long-decode prose prompt (`93` generated tokens, `draft_depth=3`, `temperature=0.0`) concurrent with continuous `cad_long` synthesis *(distinct from short burst doorbell turns, where speculative draft acceptance reaches `~98.7–99.2 tok/s` isolated and `~35–42 tok/s` during overlapping clause-2+ streaming)*:

| Mode | LLM TTFT (ms) | LLM Decode (tok/s) | Concurrent TTS TTFA (ms) | Concurrent TTS RTF |
| --- | ---: | ---: | ---: | ---: |
| Isolated `gemma-4-E4B-it` (3 reps) | `40.4` | **`49.14`** | — | — |
| Concurrent + `base-q8` (ABBA, 4 reps) | `80.1` | `22.14` | `97.8` | `3.75×` |
| Concurrent + `base-q4` (ABBA, 4 reps) | **`72.5`** (`-9.5%`) | **`24.97`** (`+12.8%`) | **`82.9`** (`-15.2%`) | **`4.18×`** (`+11.5%`) |

*One `Slot 4 Q8 r2` run dipped to `16.93 tok/s` / `2.59× RTF`; the median above uses the full 4-rep ABBA set (`22.61, 22.19, 22.10, 16.93` vs `25.01, 25.18, 24.89, 24.93`).*

## Gate Verdict & Root-Cause Findings

- **PASS:** Kernel unit tests (`q4_test.loom` + `q8_test.loom` after WG-reduce fix), memory reduction (`-588.0 MiB` / `-616.6 MB`), **`cad_tiny` (`tokens < 16`) TTFA fix (`725.4 → 114.6 ms` warmed, faster than Q8's `118.3 ms`)**, canonical & real-corpus round-trip WER (`0.000` canonical regression; `3.62% → 2.17%` real corpus), zero clipping, fewer internal quiet frames (`70 → 26`), serial/concurrent TTFA & RTF, and concurrent LLM TTFT/throughput (`-7.6 ms`, `+12.8%`).
- **HELD (awaiting sign-off before promotion):**
  1. **Duration delta > ±10%** on **5/11 canonical phrases** (`db_01` `-19.0%`, `db_05` `-17.5%`, `cad_med` `-12.7%`, `cad_tiny` `+11.1%`, `db_06` `-10.9%`) and **8/20 real-corpus replies** (max `19.4%`). Because Qwen3-TTS samples discrete codec tokens autoregressively, human listening on paired real-corpus WAVs is required to judge whether the speaking-rate shift feels natural or rushed (or whether mixed precision keeping `down_proj` or layers 0/27 in `Q8` is warranted).
  2. **Full E2E doorbell ABBA suite** after the `tokens < 16` fix (verify `0` leaks, `9/9` notify, `6/6` end, `3/3` barge-in, and burst doorbell `tok/s` recovery).
- **Key architectural insight:** Cutting Talker 28L DRAM traffic by `-616.6 MB` (`-41.2%` of Talker linears) recovered `+12.8%` concurrent `gemma-4-E4B-it` decode throughput (`22.14 → 24.97 tok/s`), confirming that concurrent Strix Halo contention is **not** solely Talker weight bandwidth — the `F32` Code2Wav ConvNet vocoder, `Q8` 5-layer Code Predictor (`15` steps/frame), and shared GFX queue scheduling (`completion_spin_ns`) account for the bulk of the remaining `49.14 → 24.97 tok/s` gap.

## Follow-Up: Opt-In FP16 Code2Wav Preset (`base-q4-c16`, `perf/codec-f16` @ `e5c4c37`)

Branch `perf/codec-f16` in `astyrrian1/qwen3-tts-loom` adds an opt-in sibling preset **`base-q4-c16`** (`tts.weight_quant = 3`, compiled via separate `commands_q4_c16.cxx` / `source_q4_c16` to leave `base-q4` bit-for-bit untouched and stay under Loom's `UINT16_MAX` value-ID limit). It packs the 19 heavy Code2Wav conv weights (`transconv` + dilated `conv7`) and 4 ConvNeXt `pwconv1/2` linears from `F32` (`283.8 MB`) to `FP16` (`141.9 MB`, **`-135.34 MiB`**) at load time, keeping **all LDS tiles, FMAs, biases, and SnakeBeta math in full FP32**.

- **Preset `weights_bytes`:** `2,490,732,676 B` (`base-q4`) → **`2,348,820,612 B`** (`base-q4-c16`, **`-135.34 MiB` / `-141.9 MB`**).
- **Compile-report (`amdgpu:gfx1151`):** `0` VGPR spills (`spill_row_count: 0`, `spill_materialization_batch_count: 0`), `0 B` private memory, and `100%` modeled occupancy (`16` subgroups/SIMD) across all representative `*_f16w` tiled conv/transconv and `pack_*_f16` kernels.
- **GPU unit parity (`loom-test`, `amdgpu://0`):** **`6/6` PASS** (`parity_pw1_4096x1024`, `parity_pw2_add_1024x4096`, `parity_up0_1024x1024x2`, `parity_b1_tc_1536x768x16`, `parity_dec0_snake_1024x1536x7`, `parity_b1_c1_snake_768x768x7`) at **`atol=2.0e-3, rtol=2.0e-3, nan(different)`**.
- **Staging real-corpus evaluation (vs live `base-q4` on `:13320`, `n=11` canonical + `n=21` real replies):**

| Metric | `base-q4` (live) | `base-q4-c16` (staging) | Delta / Notes |
| --- | ---: | ---: | --- |
| Canonical round-trip WER mean (`n=11`) | `0.0065` | **`0.0000`** | improved (`0` errors) |
| Real-corpus round-trip WER mean (`n=21`) | `0.0367` | **`0.0354`** | **`0` regression** |
| Serial TTFA / RTF median (all 32 clips) | `65.4 ms / 5.00×` *(canon)* | **`64.8 ms / 4.67×`** | `clip=0`, `nan=0`, `min_margin=+32.3 ms` |
| Unaligned log-mel cosine (canon / real mean) | — | `0.7611 / 0.7478` | autoregressive duration shifts (`-8.8%` to `+21.8%`); kernel parity proven via `loom-test` `6/6` |
| Concurrent Gemma decode ABBA (`4` slots) | `50.30 tok/s` | **`54.77 tok/s`** | **`+8.9%`** median *(steady-state slots 3/4: `55.07` vs `54.77 tok/s`)* |
| Concurrent TTS RTF median (ABBA) | `3.11×` | **`4.30×`** | **`+38.1%`** median *(Slot 1 `Q4` had `-1.9 ms` cold jitter; `C16` min `+33.9 ms`)* |

- **Status:** Superseded live by **`base-q4-c16-p4`** below (previously promoted live on `:13320` at `perf/codec-f16` @ `e5c4c37`). Instant rollback remains available via `.bak-pre-c16` (`base-q4`) or `.bak-pre-p4` (`base-q4-c16`). Live smoke verified on both custom voices (`ttfa=70.4 ms / 4.95× RTF` and `ttfa=62.0 ms / 5.08× RTF`, `clip=0`, exact Granite STT round-trip).

## Follow-Up 2: Code Predictor 5L `Q4_1-32` (`base-q4-c16-p4`, `perf/predictor-q4` @ `fd0fb3b`)

Branch `perf/predictor-q4` in `astyrrian1/qwen3-tts-loom` adds opt-in **`base-q4-c16-p4`** (`tts.weight_quant = 4`, `commands_q4_c16_p4.cxx` / `source_q4_c16_p4`, leaving `base-q4-c16` untouched). It quantizes the 5-layer Code Predictor linear matrices (`q/k/v/o/gate/up/down`, executed 15× per codec frame) to planar **`Q4_1-32`**, while keeping `lm_head.*`, `small_to_mtp_projection`, and `codec_head` in `Q8-32` and the 19 heavy Code2Wav convs + 4 ConvNeXt `pwconv1/2` weights in `FP16`.

- **Preset `weights_bytes`:** `2,348,820,612 B` (`base-q4-c16`) → **`2,314,414,212 B`** (`base-q4-c16-p4`, **`-34.4 MB` / `-32.8 MiB`**; **`-756.2 MiB` total vs `base-q8`**).
- **Compile-report (`amdgpu:gfx1151`):** **`0 B` private memory** and **`0` VGPR spills** across all 8 new Q4 predictor kernels (`100%` modeled occupancy on all 4 M=1 decode kernels + `po_m2` + `pdown_m2`; `75%` `gateup_m2`; `62%` `qkv_m2`).
- **Real-corpus evaluation (`:13328` staging vs live `:13320` `base-q4-c16`, `n=11` canonical + `n=21` real replies):**

| Metric | `base-q4-c16` (prior live) | **`base-q4-c16-p4`** | Delta |
| --- | ---: | ---: | --- |
| Canonical round-trip WER mean (`n=11`) | `0.0000` | **`0.0000`** (`11/11` exact) | tie |
| Real-corpus round-trip WER mean (`n=21`) | `0.0354` | **`0.0319`** | **`-0.0035` better** |
| Solo canon / real median TTFA & RTF | `~65 ms / ~5.0×` | **`62.4 ms / 5.37×`** & **`62.0 ms / 5.32×`** | **`+7–8%` faster** |
| Clipping / NaN samples | `0 / 0` | **`0 / 0`** | clean |
| Interleaved ABBA conc. Gemma decode (`6` pairs) | `59.75 tok/s` | **`63.99 tok/s`** | **`+7.1%`** |
| Interleaved ABBA conc. TTS RTF / TTFA | `4.654× / 90.5 ms` | **`5.030× / 89.6 ms`** | **`+8.1%` / `-0.9 ms`** |

- **Staging margin caveat:** 25/27 staging runs hit **`85.3 ms`** zero-hold margin (above all 6 `c16` ABBA slots `79.3–84.1 ms`); two isolated preemption spikes (`real_long_07` `15.0 ms` and ABBA slot 11 `1.5 ms`, both positive, zero underruns) occurred during co-resident staging.
- **Live promotion & 10-call verification (`:13320`, no co-resident `:13328`):** **`PROMOTED_LIVE`** — **10/10 calls** (5 solo incl. `real_long_07` on both custom voices + 5 concurrent TTS + `img_plus_aud_5s`) hit **`85.3 ms` min margin** and **`clip=0`** (solo `59.4–63.6 ms / 5.33–5.52×`; concurrent `67.52 tok/s` median / `70.75 tok/s` peak, `4.24×` RT). Post-Loop-6 uncontended 4-rep concurrent run reached **`69.45 tok/s` median / `4.346×` TTS RTF / `94.0 ms` TTFA / `85.3 ms` margin**.
- **Rollback:** Restore `qwen3-tts.json` and `render-model-card.py` from `.bak-pre-p4` (`base-q4-c16`) or `.bak-pre-c16` (`base-q4`), then restart `halo-loom-serve.service`.
