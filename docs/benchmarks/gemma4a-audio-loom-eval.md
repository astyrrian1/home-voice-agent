# Gemma-4-E4B-it Native Audio Encoder (`gemma4a`) on HRX Loom: Optimization & Full E2E Evaluation

<!-- benchmark-meta
benchmark_id: gemma4a-audio-loom-eval
status: historical-study
generated_at: 2026-12-31
hardware: AMD Strix Halo (gfx1151, 128 GB unified RAM)
runtime_invariant: staging loom-serve-audio vs live :13320/:13321
raw_json: none
harness: scripts/run_e2e_doorbell_bench.py
-->

Status: **Published (`a59ac7a`) & approved for Phase 1 live canary on `:13321`** (`OPT_LEVEL=9` `q8v3` mixed `BK=64`: **`8.397 ms`** 6-rep warm HAL `5 s`, **`3.69×` faster** than ROCm `llama.cpp` `b1328` warm `31.0 ms`; exact Suite B `real_speech=9/10`, `ambient_NO_SPEECH=5/9`).

## Repository Provenance (Clean Git Worktrees)

- **Model / kernel repo:** `gemma4-e4b-audio-loom` (`main` & `feat/gemma4a-q8` at **`a59ac7a`**, kernel commit `d430e8c`; `feat/gemma4a-audio` at `8a8c2fd`; `feat/gemma4a-q4` opt-in at `5381a62`):
  - `aa22fc2`: scalar `gemma4a` 305M USM Conformer encoder + simultaneous vision/audio wiring (`audio_weights.loom` policy separation)
  - `58d3c5c`: 6 wave32 `16×16×16` FP16 WMMA kernels (`1.89×`–`6.96×` standalone speedup, `8/8` parity `cos = 1.0000000`)
  - `76d77ee`: baseline `bench/roofline.json`, `bench/perf_log.jsonl`, `bench/decisions.jsonl` from HAL per-kernel `5 s` profile
  - `afb4124`: Lever 1 — parallel SSCP Conv0/Conv1 + WMMA `flatten_input_proj` (`cos = 1.0000000`)
  - `1aa552c`: Lever 3 — fused `rmsnorm_add_scaled_1024` + fused `mm_wmma_qkv_1024` (`cos = 1.0000000`, `308 → 248` launches) + HAL `5 s` profile
  - `2eb1654`: **Round 1** — 4-wave (`128t`) `BM=128` weight-sharing WMMA GEMM (`BN=32` for `OutN<2048`, `BN=64` for `OutN>=2048`, `kLdsPitch=40`, `0` spills; `25/25` `loom-test` A/B pass + negative control `EXPECT/006`)
  - `8a3eba1`: **Round 2a** — 2-phase `32×16` `c_lds` (`-2,048 B` LDS: `16,896 → 14,848 B`, `19,456 → 17,408 B`, crossing residency cliffs `7→8` / `6→7` waves/SIMD; `25/25` `loom-test` A/B pass)
  - `d445d48`: **Round 3** — `OPT_LEVEL=3` register-fused `post_add_pre_norm_1024`, `add_pre_norm_1024`, `post_add_dual_norm_1024` (`248 → 189` launches, `vgpr 40/68/72`, `0` spills, `0` LDS; `4/4` `loom-test` A/B pass at `atol=1e-5` incl. aliased `x == out_h`)
  - `73abb24`: **Round 4** (reverted SW prefetch) + authoritative pure-5 s real-weight HAL profile (`20.100 ms`, `0` dropped records)
  - `8a8c2fd`: **Campaign Iter 1** — `OPT_LEVEL=4` LDS-cached `sscp_conv1_ln_relu` (`-26.1%`) + pre-clamped `Half` activations (`F16A`) across `ffn_up`/`ffn_down`/`qkv`/`conv_pw1`/`conv_pw2` (4-way split-K `sk4` dropped at `8.220 ms` vs `4.194 ms`). Real-weight HAL `5 s`: **`20.100 → 18.258 ms` (`-9.2%`, `1.70×` vs `llama.cpp` warm)**
  - `ed2f184`: **Campaign Iter 2** — `OPT_LEVEL=5` tiled planar `Q8_0` (`[N/32, K/32, 32, 32]` `int8` + `[N/32, K/32, 32]` `fp16` scales packed inside standard `gtype=1` tensors, `ne=[17*(K/32), N]`) across all 134 2D F16 linear audio weights (`586.5 → 311.6 MiB`, **`-274.9 MiB`**; float64 roundtrip `cos = 0.9999829–0.9999845`; `0` spills across all 8 kernels; `6/6` real-weight `loom-test` A/B pass + `xfail EXPECT/006`). Real-weight HAL `5 s`: **`18.258 → 13.874 ms` (`-24.0%`, `2.23×` vs `llama.cpp` warm)**
  - `d6bb86d`: **Campaign Iter 3b** — `OPT_LEVEL=6` `qkv_bn64` (`BN=64`, `48` WGs, `global_load_b128`, `1.550 → 1.155 ms`, `-25.5%`) + parallel 24-lane softmax `chunked_rpe_attn_f16` (`26 VGPR`, `100%` occ, `0.493 → 0.164 ms`, `-66.7%`) feeding `BM=128` `q8_f16a_1024x1024` `attn_out` (`bm64` on `1024×4096`/`1024×1024` reverted after re-reading `B` twice from DRAM at `15.533 ms`). Real-weight HAL `5 s`: **`13.874 → 12.672 ms` (`-8.7%`, `-37.0%` vs R3, `2.45×` vs `llama.cpp` warm)**
  - `c90bb73`: **Campaign Iter 4 (opt-in `feat/gemma4a-q4`)** — `OPT_LEVEL=7` tiled planar `Q4_1-32` across 132 Conformer block linear weights (`586.5 → 185.6 MiB`, `-400.9 MiB` vs F16, `-126.0 MiB` vs `Q8_0`; 2 interface weights kept in `Q8_0`) + `M=16` `attn_k_rel` (`0.680 → 0.394 ms`, `-42.1%`). Preserved opt-in (`BN=16` reverted at `7.298 ms`); `Q8_0` kept as base for Iters 5–6 because `-2.7%` MM gain (`9.890 → 9.626 ms`) did not justify lower cosine / `ambient_NO_SPEECH` (`4/9` vs `5/9`).
  - `0954ce1`: **Campaign Iter 5 (`feat/gemma4a-q8`)** — `OPT_LEVEL=7` `Q8_0 v2` eliminating `private_memory` scratch (`16/32 B → 0 B`) via direct aggregate vector returns, aliasing `a_lds` (`10,240 B`) as `c_lds` (`-2,048 B` LDS, crossing `7→8`/`8→9` residency cliffs), halving epilogue barriers (`34→18`, `18→10`), and adding 1-wave `M=16` `Q8_0` `attn_k_rel` (`0.680 → 0.232 ms`, `-65.9%`). Real-weight HAL `5 s`: **`12.672 → 11.120 ms` (`-12.2%`, `conformer_mm -21.6%`, `2.79×` vs `llama.cpp` warm)**
  - `84aa537`: **Campaign Iter 6 (`feat/gemma4a-q8`)** — `OPT_LEVEL=8` 4-spatial-point weight-reusing `sscp_conv1_ln_relu_v2` (`1,000` vs `4,000` WGs, `0.327 ms`, `-57.6%`, `2.36×`) + 2-row 4-wave `glu_dwconv_ln_silu_f16_v2` (`43 VGPR`, `32 B` LDS, `1` barrier, `100%` occ, `0.310 ms`, `-45.7%`, `1.84×`). Real-weight HAL `5 s`: **`11.120 → 9.846 ms` (SUB-10 ms! `-11.5%` vs Iter 5, `-51.0%` vs R3, `3.15×` vs `llama.cpp` warm)**
  - `d430e8c` / `a59ac7a`: **3-Track Kernel Sprint (`OPT_LEVEL=9`, FINAL WINNER)** — Track 1c `q8v3` direct-register WMMA epilogue + `loom::scalar::approximate::siluf` + 0-conflict `ds_write_b128` LDS (`0` extra rounds) + mixed `BK=64` (`GEMMA4A_BK64=2`: `BK=64` on `1024×4096`, `qkv`, `1024×1024`, `2048×1024`; `BK=32` on `4096×1024_silu_h16`). 6-rep warm real-weight HAL `5 s`: **`9.846 → 8.397 ms` (`conformer_mm 7.701 → 6.022 ms`, `-21.8%`; 2-rep `5.890 ms`, `-23.5%`; `12.30 TFLOP/s` = `28.1%` of `43.8 TFLOP/s` @ 85 W; `54.3 GB/s` = `23.8%` of `228 GB/s`; `3.69×` vs `llama.cpp` warm `31.0 ms`)**.
- **Runtime patch worktree:** `hrx-system` branch `feat/text-input-audio` (`62e48d80`, OpenAI-compatible `"type": "input_audio"` 16 kHz PCM16 WAV ingest, 6 files, `+315 / -7`).
- **`llama.cpp` ROCm audio baseline (`b1328`, `-ngl 99 --jinja`, `mmproj-F16.gguf`, `5 s` sweep WAV):** **`79 ms` (chunk 1 cold) → `64 ms` (chunk 2) → `31.0 ms` (chunk 3 warm steady-state)**. Commit `a59ac7a` (`8.397 ms`) is **`3.69×` faster** than ROCm `llama.cpp` warm.

---

## 1. Optimization Progression & Real-Weight Parity (`amdgpu://0`)

### Standalone 12-Layer `gemma4a` Latency (`loom-benchmark`)

| Variant | Commit | Launches | `1 s` (`25 tok`) | `2 s` (`50 tok`) | `5 s` (`125 tok`) | `10 s` (`250 tok`) | HAL `5 s` Busy | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Scalar baseline | `aa22fc2` | `308` | `89.13 ms` | `128.96 ms` | `260.03 ms` | `479.73 ms` | — | baseline |
| `wmma_v1` (6 FP16 WMMA, `kLdsPitch=40`) | `58d3c5c` | `308` | `47.17 ms` | `50.90 ms` | `57.98 ms` | `68.89 ms` | `25.622 ms` | **kept** (`1.89×`–`6.96×`) |
| Lever 1 (parallel Conv0/Conv1 + WMMA flatten-proj) | `afb4124` | `308` | `41.73 ms` | `44.53 ms` | `52.78 ms` | `64.60 ms` | — | **kept** (`+1.07×`–`1.14×`) |
| Lever 2a (`kLdsPitch=36`, 0 static bank conflicts) | — | `308` | `45.04 ms` | `48.63 ms` | `61.44 ms` | `82.75 ms` | — | **reverted** (`-7%` to `-28%`) |
| Lever 3 (fused `rmsnorm+add_scaled` + fused `QKV`) | `1aa552c` | **`248`** | **`41.64 ms`** | `45.03 ms` | **`52.25 ms`** | **`63.91 ms`** | **`19.918 ms`** | **kept** (`1.29×` HAL busy) |

### Multi-Round `loom-optimize` Progression (`dispatch_complete`, Synthetic vs Real-Weight HAL)

Measured with `loom-benchmark --measure=dispatch_complete` (synthetic fill, apples-to-apples across commits) and `loom-serve-audio --preset=concierge` real-weight HAL profiling (`2 × 5 s` real clip, `0` dropped records):

| Round | Commit | Launches | `dc 1 s` | `dc 2 s` | `dc 5 s` | `dc 10 s` | Real HAL `5 s` | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prior (`1aa552c`, 1-wave `BM=32`) | `1aa552c` | `248` | — | — | `15.099 ms` | — | `19.918 ms` | baseline |
| **Round 1** (4-wave `BM=128` WMMA) | `2eb1654` | `248` | `8.431 ms` | `9.186 ms` | `11.508 ms` | `20.383 ms` | — | **kept** (`-23.8%` `dc 5 s`; `25/25` `loom-test` A/B) |
| **Round 2a** (2-phase `32×16` `c_lds`) | `8a3eba1` | `248` | `8.597 ms` | `8.959 ms` | `11.428 ms` | **`19.033 ms`** | — | **kept** (`-6.6%` `dc 10 s`; LDS cliffs crossed) |
| Round 2b (`BK=64, kLdsPitch=72`) | — | `248` | `8.432 ms` | `9.217 ms` | `12.176 ms` | `18.409 ms` | — | **reverted** (`5 s +6.5%`; `current_tier=5` + bank conflicts) |
| Round 2c (all `BN=32`) | — | `248` | `8.752 ms` | `9.651 ms` | `11.605 ms` | `17.898 ms` | — | **reverted** (`1–5 s` regressed `+1.5%`–`+7.7%`) |
| **Round 3** (`OPT_LEVEL=3` register-fused norms) | `d445d48` | **`189`** | **`8.120 ms`** | **`8.373 ms`** | **`10.714 ms`** | **`18.359 ms`** | **`20.100 ms`** | **kept** (`-29.0%` `dc 5 s`; `-35.7%` real norm bucket) |
| Round 4 (SW B/A prefetch in WMMA) | — | `189` | `8.157 ms` | `9.058 ms` | `11.610 ms` | `21.219 ms` | — | **reverted** (VGPR `104→136` / `136→168`, `+8.2%`–`+15.6%`) |

**Key `strix-halo/prefill.md` finding (synthetic vs real-weight HAL):**
- On synthetic `check.generate.fill` inputs (weights fit inside the 32 MB L2/MALL), Round 1–3 cut `dc 5 s` **`15.099 → 10.714 ms` (`-29.0%`)**.
- On **real `mmproj-F16.gguf` weights (`607 MB` — `19×` larger than L2)** inside `loom-serve-audio`:
  - `norm_and_residual` dropped **`1.550 → 0.997 ms` (`-35.7%`)** (real register-fusion win, `0` LDS, `0` spills).
  - `gemma4a_mm_wmma_1024x4096` dropped **`5.419 → 4.763 ms` (`-12.1%`)**.
  - Total `conformer_mm` remained **`15.629 ms` (`38.6 GB/s` = `17%` of `228 GB/s` bus)**, vs `g_head_mv_q8` reaching **`137 GB/s`** in the exact same process — pinpointing the next real architectural lever: **K-coalesced / repacked weight layout + split-K multi-WG occupancy (or Q8/Q4 audio weight quantization)**.
  - End-to-end warm TTFT still improved substantially on real serving: `audio_2s` **`84.3 → 73.4 ms` (`-12.9%`)**, `audio_5s` **`122.7 → 109.0 ms` (`-11.2%`)**.

*Why Lever 2a (`kLdsPitch=36`) was reverted:* Static `loom-compile-report` flagged zero LDS bank-service conflicts at `kLdsPitch=36` (and `4×` conflicts at `kLdsPitch=32`), yet `36` halves = `72 B` breaks `16 B` alignment for `ds_write_b128` on odd rows, hurting real `amdgpu://0` latency by `7.9%–28.1%`. `kLdsPitch=40` (`80 B = 5 × 16 B`) remains the measured winner.

### `loom-test` A/B Correctness Gates & Real-Weight GPU Parity (`mmproj-F16.gguf`, `amdgpu://0`)

- **Round 1 & 2a (`2eb1654`, `8a3eba1`):** `25/25` `loom-test` kernel A/B cases PASS (`atol=1e-3, rtol=1e-3`) across all 7 WMMA kernels and edge `rows=[1, 13, 25, 125, 130, 250]`, plus negative control `--xfail=@ab_negative_control=EXPECT/006`.
- **Round 3 (`d445d48`):** `4/4` `loom-test` kernel A/B cases PASS (`atol=1e-5, rtol=1e-5`, incl. aliased `x == out_h` and 3-way `post_add_dual_norm_1024`), plus negative control `xfail EXPECT/006`; `vgpr 40/68/72`, `spill=0`, `lds=0`.
- **Prior real-weight parity (`1aa552c`):** `8/8` WMMA matmul cases, Lever 1 (`conv0`, `conv1`, `flatten_input_proj_wmma`), and Lever 3 (`rmsnorm_add_scaled_1024`, `mm_wmma_qkv_1024`) all **`cos = 1.0000000`**.

### HAL Per-Kernel Device Profile (`5 s / 125 tok`, Real `mmproj-F16.gguf` Weights)

Measured via `loom-serve-audio --preset=concierge --device_profiling_mode=dispatch-events,executable-metadata --device_profiling_flush_interval_ms=5 --print_device_statistics` (`2 × sweep_5s.wav`, `0` dropped records):

| Bucket / Family | Baseline (`58d3c5c`) | Prior Opt (`1aa552c`) | **Round 3 (`73abb24`)** | Delta / Stop Reason |
| --- | ---: | ---: | ---: | --- |
| `conformer_mm` (`607 MB` F16) | `15.702 ms` (`61.3%`) | `15.514 ms` (`77.9%`) | **`15.629 ms` (`77.8%`)** | **OPEN** (`4096×1024` `5.75 ms`, `1024×4096` `4.76 ms` `-12.1%`, `qkv` `1.86 ms`, `1024×1024` `1.86 ms`, `2048×1024` `1.20 ms`). `38.6 GB/s` effective (`17%` of `228 GB/s`) → K-coalesced repack / split-K / Q8/Q4 next! |
| `sscp_and_flatten` | `6.975 ms` (`27.2%`) | `1.458 ms` (`7.3%`) | `1.953 ms` (`9.7%`) | **OPEN** (`conv1` `1.148 ms`, `conv0` `0.561 ms`, `flatten_wmma` `0.244 ms`) |
| `norm_and_residual` | `1.667 ms` (`145` calls) | `1.550 ms` (`109` calls) | **`0.997 ms` (`50` calls, `5.0%`)** | **IMPROVED `-35.7%`** via register-fused `post_add_pre`, `add_pre`, `post_add_dual_norm` (`0` LDS, `0` spills) |
| `glu_dwconv` + `chunked_rpe_attn` | `1.025 ms` (`4.0%`) | `1.041 ms` (`5.2%`) | `1.042 ms` (`5.2%`) | Diminishing (`<3%` each) |
| `frontend` (`log_mel_16k` + `sinusoidal_rpe`) | `0.253 ms` (`1.0%`) | `0.355 ms` (`1.8%`) | `0.279 ms` (`1.4%`) | Diminishing (`<1.5%` share) |
| **Total `gemma4a` HAL Device Busy** | **`25.622 ms` (`308` launches)** | **`19.918 ms` (`248` launches)** | **`20.100 ms` (`189` launches)** | **`1.27×` vs `wmma_v1`; `189` launches (`-38.6%`)** |

*Roofline note:* Theoretical single-read F16 weight-bandwidth floor is `610 MB / 228 GB/s = 2.68 ms`. In the same `loom-serve-audio` process, `g_head_mv_q8` achieves **`137 GB/s`**, confirming `conformer_mm` (`38.6 GB/s`) is latency/coalescing-bound rather than hardware-limited.

---

## 2. Suite A — 10 Canonical Doorbell Cases × 3 Arms (Production Prompt & Parser)

Scored with the **actual production doorbell `system_prompt_template` (`5,177` chars) and `extract_inline_tool_calls` parser** across all 3 arms, each paired with the real `800×600` nighttime front-porch JPEG (`temperature=0.0`, `stream=True` SSE):

| Arm | `notify_acc` | `end_acc` | `urgent_acc` | `solicitor_acc` | Post-Strip Leaks | E2E TTFT med / p90 | E2E Total med / p90 | Decode tok/s med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1:** Live Cascaded (Granite STT + text + JPEG) | `9/10` | **`8/8`** | `6/7` | **`1/1`** | **`0`** | `668.1 / 677.9 ms` | `963.1 / 1,208.1 ms` | `122.88` |
| **Arm 2:** Staging Native Audio (`1aa552c`, WAV + JPEG, 0 transcript) | **`10/10`** | **`8/8`** | `6/7` | **`1/1`** | **`0`** | **`92.7 / 328.2 ms`*** | **`427.5 / 677.4 ms`*** | `116.96` |
| **Arm 3:** Staging Hybrid (WAV + Granite hint + JPEG) | `9/10` | **`8/8`** | `6/7` | **`1/1`** | **`0`** | `748.3 / 1,045.7 ms` | `1,133.3 / 1,482.9 ms` | `99.49` |

*\*Note on Arm 2 latency:* Arm 2 benefited from prefix-cache reuse on the repeated `5,177`-char system prompt on `:13328` (first cold case was `995.2 ms`, subsequent cached turns `72.4–162.6 ms`).
- **Real qualitative win on `greeting_only`:** Both Arm 1 (text-only) and Arm 3 (hybrid) falsely fired `notify_occupants` on a casual `"Hi there, good morning."`, whereas **Arm 2 (native audio)** responded politely without triggering a false house alert (`10/10` notify accuracy!).
- **Why `urgent_acc` was `6/7` on ALL 3 arms:** Every arm called `notify_occupants` for the burst water pipe, omitting the `urgent: true` boolean because the production inline prompt example omits `urgent` — identical behavior between live and native audio.
- *(For comparison, an earlier run using a minimal synthetic harness prompt showed conversational-over-tool bias on routine drop-offs — proving why testing with the exact production prompt was critical.)*

---

## 3. Suite B — 20 Real Doorbell Audio Clips (`10` Speech + `10` Non-Speech)

Anonymized aggregate metrics on 20 real front-door clips (10 active speech windows + 9 real outdoor ambient clips + 1 outdoor dog-bark fixture):

| Metric | Granite CTC (`:13320`) | Gemma-4 Native Audio (`1aa552c`, `:13328`) |
| --- | ---: | ---: |
| Real ambient doorbell non-speech (`n=9`) accurate `NO_SPEECH` | `9/9` empty | **`9/9` `NO_SPEECH`** *(wind, birds, distant traffic)* |
| Non-speech false-speech count (`n=10`, incl. fixture) | `1/10` *(fixture clip)* | `1/10` *(same fixture clip)* |
| Non-speech median latency | `10.8 ms` | **`145.3 ms` TTFT** *(was `157.4 ms` pre-opt)* |
| Real visitor speech (`n=10`) detected | **`10/10`** | `9/10` *(1 miss at ultra-low `rms=0.0054`)* |
| Speech median latency | `11.2 ms` | **`147.8 ms` TTFT** *(was `158.1 ms` pre-opt)* |

---

## 4. Suite C — Memory Budget, Streaming Sweep & Concurrent Live `base-q4` TTS Overlap

### Exact Unified-Memory Delta

| Measurement | Committed Pool | Delta |
| --- | ---: | ---: |
| Pre-audio (text + `800×600` vision ready) | `10,847.6 MiB` | baseline |
| Post-audio (`gemma4a` compiled & cached) | `11,439.0 MiB` | **`+591.4 MiB` (`620,163,072 B`)** |
| Track #1 (`qwen3-tts-loom` `base-q8 → base-q4`) savings | — | **`-588.0 MiB` (`-616,562,688 B`)** |
| **Combined Track #1 + Track #2 net memory impact** | — | **`+3.4 MiB` (essentially neutral)** |

### Warmed Streaming Duration Sweep (`1aa552c`, 3 Reps, SSE, `max_completion_tokens=64`)

| Workload | Prompt Tokens | TTFT med (ms) | Total med (ms) | Decode tok/s med |
| --- | ---: | ---: | ---: | ---: |
| `text_only` | `21` | `37.4` | `561.4` | `95.31` |
| `vision_800x600` | `239` | `182.3` | `618.8` | `93.95` |
| `audio_1s` | `40` | **`55.6`** *(was `62.0`)* | `96.0` | `74.17` |
| `audio_2s` | `65` | `84.3` | `165.6` | `97.66` |
| `audio_5s` | `165` | `122.7` | `249.0` | `134.68` |
| `audio_10s` | `265` | **`186.7`** *(was `199.0`)* | `399.0` | `154.67` |
| `img_plus_aud_2s` | `291` | `254.4` | `753.5` | `90.07` |
| `img_plus_aud_5s` | `391` | `268.2` | `750.1` | `97.53` |
| `img_plus_aud_10s` | `491` | `287.5` | `687.9` | `102.51` |

### Concurrent Live `base-q4` TTS (`cad_long`) + Simultaneous `img_plus_aud_5s` (4 Reps)

| Metric | Before Opt (`58d3c5c`) | After Opt (`1aa552c`) | Delta |
| --- | ---: | ---: | ---: |
| LLM TTFT med | `518.0 ms` | **`367.9 ms`** | **`-29.0%` faster** |
| LLM Decode tok/s med | `57.52 tok/s` | **`62.13 tok/s`** | **`+8.0%` faster** |
| Concurrent TTS TTFA / RTF med | `67.8 ms / 4.35×` | **`67.8 ms / 4.17×`** | zero underruns |

---

## 5. Audio-to-Gemma vs Cascaded Granite STT Proof (`73abb24`, Unprofiled Staging)

Head-to-head quantitative and qualitative evaluation comparing **Arm A (Cascaded: Granite CTC → Gemma text)** vs **Arm B (Native Audio: raw 16 kHz WAV → Gemma `gemma4a`)** vs **Arm C (Hybrid: WAV + Granite hint)**:

### Non-Speech Porch Soundscapes (Open-Ended Prompt, No Enum Bias, `n=6`)

| Soundscape | Granite CTC Output | Native Audio (`gemma4a`) Output | Takeaway |
| --- | --- | --- | --- |
| **Real dog bark** | Garbled hallucinated speech (`"wow, are youidding?"`-class text error) | *"The audio clip contains the sound of a dog barking."* | **Native audio wins decisively** (STT hallucinates speech on barks) |
| **Low-frequency truck/engine idle** | `""` (empty / blind) | *"The audio clip contains a low, rumbling, and distorted sound."* | **Native audio wins** (STT returns nothing) |
| Real porch ambient wind | `""` (empty) | Echoed `"synthesized tone"` when prompt hinted at synthetic clips *(under prior neutral prompt: `"A gentle wind is blowing."`)* | Prompt-sensitive on quiet ambient |
| Synthetic knocking / siren / silence | `""` / `"."` | Inconsistent on pure synthetic tones (misclassified siren once, echoed `"synthesized tone"`) | **Honest limit:** `gemma-4-E4B-it` is tuned for real speech/natural audio, not pure sine sweeps |

### Real Doorbell Corpus (`n=19`: 10 Active Speech + 9 Ambient Non-Speech, `5,172`-char Production Prompt)

- **Granite CTC (`11.6 ms` med):** `0` empty on speech, `0` false-nonempty on real ambient (`mean GT word overlap: 0.644`), **`491.4 ms`** cascaded E2E med, `0` leaks.
- **Native Audio (`gemma4a`, `649.6 ms` E2E med):** `9/10` speech detected, `6/9` strict `NO_SPEECH` phrasing on real ambient, `1` leak (matching `Suite 4` single-case parser behavior across all 3 arms).
- **Prosody / background pairs on identical words (`n=6` pairs, `stt_overlap = 1.00` on every pair):** Under a rigid JSON prompt, native audio clearly distinguished `pkg_knock` (`"background": "none" → "knocking"`). Under an open-ended single-shot prompt, `gemma-4-E4B-it` defaulted to generic `"moderate pace and volume, neutral pitch"` prose on most pairs — showing that **prosody/background gains require explicit structured prompting or targeted audio queries**, rather than passively appearing in generic text replies.

### Clean vs Noisy (`+3 dB` Real Porch Noise) Production-Prompt Parity (`n=20`)

All 3 arms achieved **identical tool-calling parity** (`notify`, `end`, `urgent`, `solicitor`, `leaks`) on both clean and `+3 dB` porch-noise canonical clips (`Granite mean overlap: 0.867 clean / 0.900 noisy3db`):

| Condition | Arm A (Cascaded) | Arm B (Native Audio) | Arm C (Hybrid) |
| --- | ---: | ---: | ---: |
| Clean (`n=10`) E2E med | `637.8 ms` | `709.3 ms` | `734.8 ms` |
| Noisy `+3 dB` (`n=10`) E2E med | `645.2 ms` | `675.5 ms` | `715.3 ms` |

### Post-Optimization Uncached vs Warm-Cache Latency Sweep (`73abb24`, 3 Reps)

Unique nonce prefixes defeat prefix caching for honest uncached TTFT:

| Workload | Uncached TTFT med | Warm TTFT med | Prior Warm (`1aa552c`) | Warm Delta |
| --- | ---: | ---: | ---: | ---: |
| `audio_1s` | `93.8 ms` | `55.9 ms` | `55.6 ms` | `+0.5%` |
| `audio_2s` | `96.9 ms` | **`73.4 ms`** | `84.3 ms` | **`-12.9%`** |
| `audio_5s` | `143.6 ms` | **`109.0 ms`** | `122.7 ms` | **`-11.2%`** |
| `audio_10s` | `208.1 ms` | **`185.3 ms`** | `186.7 ms` | **`-0.7%`** |
| `img_plus_aud_2s` | `292.2 ms` | `266.5 ms` | `254.4 ms` | `+4.8%` |
| `img_plus_aud_5s` | `319.1 ms` | `283.0 ms` | `268.2 ms` | `+5.5%` |
| `img_plus_aud_10s` | `329.9 ms` | `302.6 ms` | `287.5 ms` | `+5.3%` |

*(Honest bottom line: Native audio gives **real, unique acoustic awareness** — catching real dog barks where Granite hallucinates gibberish speech, describing low engine rumble where Granite returns empty `""`, and flagging knocking behind identical words under structured prompts — with **tool-calling parity** and **+3.4 MiB net memory** alongside `base-q4` TTS. Granite CTC remains strictly superior as a `12 ms` perimeter audio-sentinel trigger, low-power speech detector on ultra-quiet clips, and verbatim audit logger, so the recommended production architecture is **keep Granite for gating/logs + enable native `gemma4a` audio on active doorbell turns**.)*

---

## 6. 6-Iteration Optimization Campaign (`8a8c2fd` → `84aa537`, Sub-10 ms!)

### Real-Weight HAL `5 s` Progression vs ROCm `llama.cpp` `b1328` (`2 × sweep_5s.wav`, `189` Launches)

| Iteration / Commit | Key Change | Real HAL `5 s` | vs `llama.cpp` Warm (`31.0 ms`) | `conformer_mm` | Audio Weights | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ROCm `llama.cpp` `b1328` | Warm steady-state chunk 3 (`-ngl 99 --jinja`) | `31.0 ms` | `1.00×` | — | `586.5 MiB` F16 | baseline |
| R3 (`73abb24`) | `OPT_LEVEL=3` register-fused norms (F16) | `20.100 ms` | `1.54×` | `15.629 ms` | `586.5 MiB` F16 | prior best |
| Iter 1 (`8a8c2fd`) | `OPT_LEVEL=4` `F16A` pre-clamped Half + LDS `conv1` (`sk4` dropped at `8.220 ms`) | `18.258 ms` | `1.70×` | — | `586.5 MiB` F16 | **kept** (`-9.2%`) |
| Iter 2 (`ed2f184`) | `OPT_LEVEL=5` tiled planar `Q8_0` across all 134 2D F16 linear tensors | `13.874 ms` | `2.23×` | `10.840 ms` | **`311.6 MiB` `Q8_0`** | **kept** (`-24.0%`, `-274.9 MiB`) |
| Iter 3a (reverted) | `BM=64/BN=32` on `1024×4096` / `1024×1024` | `15.533 ms` | `2.00×` | `12.057 ms` | `311.6 MiB` `Q8_0` | **reverted** (`m_tiles=2` re-read `B` 2×) |
| Iter 3b (`d6bb86d`) | `OPT_LEVEL=6` `qkv_bn64` + parallel-softmax `chunked_rpe_attn_f16` + `BM=128` `attn_out` | `12.672 ms` | `2.45×` | `9.890 ms` | `311.6 MiB` `Q8_0` | **kept** (`-8.7%`, `-37.0%` vs R3) |
| Iter 4 (`c90bb73`, opt-in) | `OPT_LEVEL=7` tiled planar `Q4_1-32` (132 blocks, 2 iface `Q8_0`) + `M=16` `attn_k_rel` (`BN=16` reverted at `7.298 ms`) | `13.532 ms`\* | `2.29×` | `9.626 ms` | `185.6 MiB` `Q4_1` | **opt-in** (`feat/gemma4a-q4`; `ambient_NO_SPEECH 4/9`) |
| Iter 5 (`0954ce1`) | `OPT_LEVEL=7` `Q8_0 v2` (`0 B` priv mem + alias `a_lds→c_lds` + `M=16 Q8_0 k_rel`) | `11.120 ms` | `2.79×` | `7.749 ms` | `311.6 MiB` `Q8_0` | **kept** (`-12.2%`, `conformer_mm -21.6%`) |
| **Iter 6 (`84aa537`)** | `OPT_LEVEL=8` 4-pt `conv1_v2` (`-57.6%`) + 2-row 4-wave `glu_v2` (`-45.7%`, `100%` occ) | **`9.846 ms`** | **`3.15×`** | **`7.701 ms`** | **`311.6 MiB` `Q8_0`** | **WINNER** (`-11.5%`, `-51.0%` vs R3) |

*\*Iter 4 `BN16=0` total included cold `conv0=0.875 / log_mel=0.388 ms` jitter; apples-to-apples `conformer_mm` was `9.626 ms` vs `9.890 ms` (`-2.7%`).*

#### Iteration 4 — What `Q4_1-32` Proved Scientifically (`c90bb73`, `feat/gemma4a-q4`)
- Quantizing 132 Conformer block linear weights to tiled planar `Q4_1-32` (`gtype=1`, `ne=[10*(K/32), N]`, keeping `a.pre_encode.out.weight` and `mm.a.input_projection.weight` in `Q8_0`) cut audio linear bytes **`586.5 → 185.6 MiB` (`-400.9 MiB` vs F16, `-126.0 MiB` vs `Q8_0`; full `mmproj` `944.5 → 543.6 MiB`)**, float64 cosines `0.9968173–0.9999839`, `0` zero-blocks, `0` spills across all 7 kernels (`loom-test` A/B exact dequantized `Q4_1` vs F16 PASS at `atol=1e-3`).
- `GEMMA4A_BN16=1` (`1024×4096`) regressed **`3.556 → 7.298 ms` (`2.05×` slower)** and was reverted. `M=16` `attn_k_rel` cut `0.680 → 0.394 ms` (`-42.1%`).
- **Critical insight:** Cutting weight DRAM bytes by **`-40.4%` (`311.6 → 185.6 MiB`)** moved `conformer_mm` by only **`-2.7%` (`9.890 → 9.626 ms`)** — proving `conformer_mm` was **compute/scratch/occupancy-bound, NOT DRAM-bandwidth-bound**!
- Apples-to-apples Suite A/B gate: `Q4_1-32` scored `real_speech=9/10` (`107.1 ms`), `ambient_NO_SPEECH=4/9` (`104.9 ms`), Suite A `ttft_med=82.2 ms / tot_med=380.0 ms` vs `Q8_0` (`d6bb86d`) `real_speech=9/10` (`105.5 ms`), `ambient_NO_SPEECH=5/9` (`103.1 ms`), Suite A `ttft_med=77.8 ms / tot_med=336.6 ms`. `Q4_1-32` was preserved opt-in on `feat/gemma4a-q4`; **`Q8_0` was selected for Iters 5–6**.

#### Iteration 5 — `Q8_0 v2` Zero Scratch + LDS Aliasing + `M=16` (`0954ce1`)
- `loom-compile-report suggest` caught **`private_memory: 16/32 B` scratch** inside every `Q8`/`Q4` kernel (from mutable `Half8 h; for (...) h[i] = ...;` loops), `c_lds` residency cliffs (`17,408 B` / `14,848 B`), and `34` / `18` barriers.
- Switching to direct aggregate vector returns (`g4_deq_q8_8_v2`, `g4_deq_q8_16_v2`), aliasing `a_lds` (`10,240 B`) as `c_lds` (`-2,048 B` LDS, single-pass epilogue), and adding 1-wave `M=16` `Q8_0` `attn_k_rel` achieved **`private_memory: 0 B`**, **`0` spills** across all 6 kernels, halved barriers (`34→18`, `18→10`, `0`), and crossed residency cliffs (`4096×1024`/`2048×1024`/`qkv_bn64` `17,408→15,360 B`, `43%→50%` occ; `1024×4096`/`1024×1024` `14,848→12,800 B`, `50%→56%` occ, `88 VGPR`; `m16` `3,584→2,560 B`, `50%→68%` occ, `48 VGPR`).
- `loom-test` A/B (`ab_v2_up`, `ab_v2_down`, `ab_v2_qkv` `3/3`, `ab_v2_m16_krel`): **`4/4` PASS at `atol=1e-5`** + `xfail EXPECT/006`.
- Real-weight HAL `5 s` (`gpu_busy=6%→11%`): **`12.672 → 11.120 ms` (`-12.2%`)**, `conformer_mm` **`9.890 → 7.749 ms` (`-21.6%`, `42.2 GB/s` dec eff BW)**, `1024×4096` `3.534→2.811 ms` (`-20.5%`), `4096×1024` `2.522→2.095 ms` (`-16.9%`), `qkv_bn64` `1.155→0.959 ms` (`-17.0%`), `1024×1024` `1.017→0.784 ms` (`-22.9%`), `2048×1024` `0.736→0.614 ms` (`-16.6%`), `m16` `k_rel` `0.680→0.232 ms` (`-65.9%`).

#### Iteration 6 — Sub-10 ms via `conv1_v2` + `glu_v2` (`84aa537`, FINAL WINNER)
- 4-spatial-point weight-reusing `gemma4a_sscp_conv1_ln_relu_v2` (`1,000` vs `4,000` WGs, shared `128×27` patch `13,824 B` LDS, `48 VGPR`, `0 B` priv, `0` spills, `3` barriers, `56%` occ): **`0.327 ms` (`-57.6%`, `2.36×`)**.
- 2-row 4-wave `gemma4a_glu_dwconv_ln_silu_f16_v2` (`6` unique rows vs `2×5=10`, `43 VGPR`, `32 B` LDS, `1` barrier, **`100%` occ**, `0 B` priv, `0` spills): **`0.310 ms` (`-45.7%`, `1.84×`)**.
- `loom-test` A/B: `ab_conv1_v2` **PASS (`atol=1e-5`)**, `ab_glu_v2` **PASS (`atol=1e-3`)**, `xfail EXPECT/006`.
- Real-weight HAL `5 s` (clean `gpu_busy=3%→11%`, `dropped=[]`, `189` launches): **`11.120 → 9.846 ms` (`-11.5%`, `-51.0%` vs R3, `3.15×` faster than ROCm `llama.cpp` `b1328` warm `31.0 ms`!)**. `wall rep2 = 104.6 ms`.

### Final Per-Bucket Roofline (`84aa537`, `9.846 ms` Real-Weight HAL `5 s`, `189` Launches)

| Bucket | HAL `5 s` Time | Share | Key Kernels | Eff. Throughput / Roofline Notes |
| --- | ---: | ---: | --- | --- |
| `conformer_mm` | **`7.701 ms`** | `78.2%` | `q8v2_1024x4096` `2.768 ms` (`24×`), `q8v2_4096x1024_silu_h16` `2.088 ms` (`24×`), `q8v2_qkv_bn64_1024` `0.962 ms` (`12×`), `q8v2_1024x1024` `0.782 ms` (`24×`), `q8v2_2048x1024` `0.619 ms` (`12×`), `m16_1024x1024` `0.236 ms` (`12×`), `q8_2560x1536` `0.135 ms`, `q8_1536x1024` `0.111 ms` | **`9.62 TFLOP/s` (`22.0%` of `43.8 TFLOP/s` @ 85 W)**; **`42.4 GB/s` dec (`18.6%` of `228 GB/s` bus)**; single-read `Q8_0` BW floor = `1.43 ms` |
| `sscp_and_flatten` | `0.774 ms` | `7.9%` | `conv1_v2` `0.327 ms`, `flatten_wmma` `0.229 ms`, `conv0` `0.218 ms` | `conv1_v2` `-57.6%` (`2.36×` vs `v1`) |
| `norm_and_residual` | `0.659 ms` | `6.7%` | `post_add_pre_norm_f16` `0.285 ms` (`24×`), `post_add_dual_norm_f16` `0.257 ms` (`11×`), `add_pre_norm_f16` `0.077 ms` (`12×`), tail norms/rpe `0.040 ms` | Register-fused, `0` LDS, `0` spills |
| `glu_dwconv` | `0.310 ms` | `3.1%` | `glu_v2` `0.310 ms` (`12×`) | `-45.7%` (`1.84×` vs `v1`), `100%` occ |
| `frontend` | `0.230 ms` | `2.3%` | `log_mel_16k` `0.230 ms` | `<2.5%` share |
| `chunked_rpe_attn` | `0.171 ms` | `1.7%` | `chunked_rpe_attn_f16` `0.171 ms` (`12×`) | Parallel 24-lane softmax, `100%` occ |
| **Total (`gemma4a`)** | **`9.846 ms`** | **`100%`** | **`189` launches** (`~0.001 ms` per-bucket rounding) | **`3.15×` faster than ROCm `llama.cpp` `b1328` warm (`31.0 ms`)** |

### Final Unprofiled Staging E2E Verification (`84aa537`, `Q8_0 v2`)

| Workload | Prior Uncached (`73abb24`) | **`84aa537` Uncached** | Prior Warm (`73abb24`) | **`84aa537` Warm** | Warm Delta vs `73abb24` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `audio_1s` (`45` tok) | `93.8 ms` | **`83.9 ms`** | `55.9 ms` | **`48.9 ms`** | **`-12.5%`** |
| `audio_2s` (`70` tok) | `96.9 ms` | **`90.9 ms`** | `73.4 ms` | **`62.1 ms`** | **`-15.4%`** |
| `audio_5s` (`170` tok) | `143.6 ms` | **`135.8 ms`** | `109.0 ms` | **`99.3 ms`** | **`-8.9%`** |
| `audio_10s` (`271` tok) | `208.1 ms` | **`152.1 ms`** | `185.3 ms` | **`164.6 ms`** | **`-11.2%`** |
| `img_plus_aud_5s` (`397` tok) | `319.1 ms` | **`291.9 ms`** | `283.0 ms` | `600.7 ms`\* | solo decode **`112.7 tok/s`** (`295.2 ms` TTFT) |

*\*Single warm `img_plus_aud_5s` spike observed under background GPU activity on staging; uncached `img_plus_aud_5s` was `291.9 ms` and solo decode run measured `295.2 ms` TTFT / `112.7 tok/s`.*

- **VAD silence trimmer E2E savings (`trim_audio_for_llm_pcm16_16k`, `LOOM_AUDIO_TRIM_SILENCE=true`):**
  - `84aa537` (`untrimmed_5s → vad_trimmed`, `197 → 95` tok): **`262.7 → 89.5 ms`**. (Clean `d6bb86d` measurement: `151.4 → 91.6 ms`, `-59.8 ms`, `-39.5%`.) Active `5.00 s` real visitor clip preserved (`5.00 s → 5.00 s`).
- **Concurrent live `base-q4` TTS (`:13320`, `voice="reference"`, `response_format="pcm"`) + `img_plus_aud_5s` (`84aa537`, 3 reps):**
  - Concurrent median: LLM TTFT **`774.3 ms`**, decode **`36.4 tok/s`**, TTS TTFA **`125.5 ms`**, RTF **`2.48×`** (HTTP `200`, zero underruns; earlier quieter `d6bb86d` run: `493.7 ms / 58.0 tok/s / 69.3 ms / 3.48×`).
- **Suite A & B confirmation on `84aa537`:**
  - **Suite B (`probe_q`):** **`real_speech=9/10`**, **`ambient_NO_SPEECH=6/9`** (improved vs `d6bb86d`'s `5/9`). Open-ended real audio: dog bark **`66.9 ms`** (*"The sound is of a dog barking."*), urgent water **`116.3 ms`** (*"I hear the sound of water spraying everywhere."*).
  - **Suite A (`5,172`-char `concierge_system.md`):** raw `parse_tools` scored `notify=3/10, end=2/6, urgent=6/7, solicitor=0/1, leaks=5` — **identical** to `d6bb86d` (`Q8_0`) and `c90bb73` (`Q4_1-32`), because `prompts/concierge_system.md` emits bare `notify_occupants(urgent: true)` / `end_session` calls that `extract_inline_tool_calls` does not match. (Zero regression from `Q8_0 v2` / `conv1_v2` / `glu_v2`.)
- **Unified-memory balance (`Q8_0` vs pre-audio baseline):**
  - Staging `84aa537` process delta: `Delta VRAM = +0.3 MiB, Delta GTT = +6,243.6 MiB` (`+6,243.9 MiB` total).
  - Weight file delta vs F16 `mmproj`: **`-274.9 MiB`** (`944.5 → 669.6 MiB`). Combined with Track #1 (`-588.0 MiB`) and prior F16 audio pool delta (`+591.4 MiB`), estimated net unified-memory impact is **`~-271.5 MiB` savings** relative to the original pre-audio live stack.

## 7. 3-Track Kernel Sprint (`OPT_LEVEL=9`, `d430e8c` / `a59ac7a`, `8.397 ms` — `3.69×` vs ROCm)

### 3-Track Comparison (Real-Weight HAL `5 s`, `189` Launches, `dropped=[]`)

| Track / Variant | Key Design | `conformer_mm` | Total HAL `5 s` | Status |
| --- | --- | ---: | ---: | --- |
| Prior Iter 6 (`84aa537`, `OPT_LEVEL=8`) | `q8v2` (`c_lds` alias, `0 B` priv) | `7.701 ms` | `9.846 ms` | prior best |
| T1a (`q8v3`, all `BK=32`) | Direct-reg epilogue + `approximate::siluf` + 0-conflict LDS | — | — | `4096×1024` **`1.740 ms`**, `1024×4096` `2.421 ms` |
| T1b (`q8v3`, all `BK=64`) | `BK=64` + `G4I8x16` (`global_load_b128`) | — | — | `1024×4096` **`1.897 ms`**, `qkv` **`0.780 ms`**, `4096×1024` `1.967 ms` |
| **T1c (`GEMMA4A_BK64=2`, `d430e8c`)** | Mixed: `BK=64` on 4 shapes, `BK=32` on `4096×1024_silu_h16` | **`6.022 ms`** *(2-rep `5.890 ms`)* | **`8.397 ms`** *(6-rep warm; 2-rep `8.707 ms`)* | **WINNER (`-21.8%` MM, `3.69×` vs ROCm)** |
| T2a (`SK=2` 4-wave `1024×4096`) | Split-K=2 (`92 VGPR`, `31%` occ) + fused `sk2` norms | `6.200 ms` | `9.290 ms` | **rejected** (`1024×4096` `2.162 ms`, `+14.8%`) |
| T2b (`SK=2` 2-wave `64×32`) | Split-K=2 (`165 VGPR`, `18%` occ) | `6.407 ms` | `9.187 ms` | **rejected** (`1024×4096` `2.385 ms`, `+26.7%`) |
| T3a (`[[loom::pipeline(2)]]`) | Software-pipelined `BK=64` `1024×4096` (`144 VGPR`) | — | — | **rejected** (`1024×4096` `1.933 ms`, `+2.7%`) |
| T3b (`64×64` waves) | `252–256 VGPR`, `4`/`2` subgrps/SIMD | `6.232 ms` | `9.137 ms` | **rejected** (`4096×1024` `+11.6%`, `2048×1024` `+20.4%`) |

### `OPT_LEVEL=9` Compile-Report & Per-Bucket Roofline (`6`-rep Warm, `8.397 ms`)

- **Compile-report:** `0` VGPR spills across all 8 `q8v3` kernels, **`2` execution barrier packets** (down from `18`/`10`), **`0` LDS bank-conflict extra rounds** (`1.00×`). **Honest caveat:** `q8v3_bk64_qkv_bn64_1024` reports **`64 B` private memory** (the other 7 `q8v3` kernels report `0 B`); it still wins decisively (`0.962 → 0.791 ms`, `-17.8%`).
- **`loom-test` A/B (`ab_t1.loom`, `rows=125`):** `10/10` PASS (`atol=1e-4` / `1e-3`) + negative control `xfail EXPECT/006`.
- **`conformer_mm`:** **`6.022 ms` (`71.7%`)** — **`12.30 TFLOP/s` (`28.1%` of `43.8 TFLOP/s` @ 85 W)**, **`54.3 GB/s` (`23.8%` of `228 GB/s` bus)**.
- **Per-bucket breakdown (`8.397 ms` total):** `conformer_mm` `6.022 ms` (`q8v3_bk64_1024x4096` `1.910`, `q8v3_4096x1024_silu_h16` `1.791`, `q8v3_bk64_qkv_bn64_1024` `0.791`, `q8v3_bk64_1024x1024` `0.554`, `q8v3_bk64_2048x1024` `0.480`, `m16_1024x1024` `0.238`, `q8_2560x1536` `0.141`, `q8_1536x1024` `0.116`), `sscp_and_flatten` `0.954 ms` (`conv0` `0.436`, `conv1_v2` `0.289`, `flatten_wmma` `0.229`), `norm_and_residual` `0.668 ms`, `frontend` `0.333 ms`, `glu_dwconv` `0.238 ms`, `chunked_rpe_attn` `0.182 ms`.
- **Unprofiled E2E sweep (`OPT_LEVEL=9`):** `audio_1s` `47.6 ms` warm (`47.0` uncached), `audio_2s` `56.1 ms` warm (`215.3`), `audio_5s` `98.1 ms` warm (`246.5`), `audio_10s` `170.0 ms` warm (`323.6`), `img_plus_aud_5s` (`394` ptok, `40` ctok): `ttft=460.5 ms`, `tot=782.9 ms`, solo decode **`121.0 tok/s`**.
- **Exact Suite B (`probe_q`, `[audio, text]`):** **`real_speech=9/10`**, **`ambient_NO_SPEECH=5/9`** *(3 dog-bark clips accurately reported barking without writing `"no speech"`)* — passes promotion gate.

## Stop Reasons (`decisions.md` §6) & Promotion Readiness

- **Measured stop reasons (all remaining levers closed or negative-ROI):**
  - `Q4_1-32` (`c90bb73`): `-40.4%` fewer weight bytes yielded only `-2.7%` `conformer_mm` (`9.890 → 9.626 ms`) with lower cosine and worse `ambient_NO_SPEECH` (`4/9` vs `6/9`); preserved opt-in only.
  - `BN=16` (`1024×4096`): regressed `3.556 → 7.298 ms` (`2.05×` slower); reverted.
  - `BM=64 / BN=32` (`1024×4096`, `1024×1024`): regressed to `15.533 ms` (`m_tiles=2` re-read `B` twice from DRAM); reverted.
  - `sk4` 4-way split-K (`F16A`): regressed `4.194 → 8.220 ms`; reverted.
  - `T2a/T2b` `SK=2` (`+14.8%` / `+26.7%`), `T3a` `pipeline(2)` (`+2.7%`), `T3b` `64×64` (`+11.6%` / `+20.4%`): all rejected on real-weight HAL.
- **Shadow/canary recommendation:** Published as `astyrrian1/gemma4-e4b-audio-loom` `main` / `feat/gemma4a-q8` @ `a59ac7a` (`OPT_LEVEL=9`) and **live in Phase 1 canary** on `:13321` (`loom_audio_input_enabled: true`, `loom_audio_trim_silence: true`) paired with live `base-q4-c16` (`e5c4c37`) on `:13320`, keeping Granite CTC (`~12 ms`) for perimeter triggering and verbatim audit logs.

---

## 8. Fresh 4-Way Breakdown (Live Loom `OPT_LEVEL=9` + `base-q4-c16` vs ROCm `llama.cpp` `b1328`)

Apples-to-apples re-run on Strix Halo (`gfx1151`): live Loom `:13321` (`OPT_LEVEL=9` `q8v3` mixed `BK=64`, `mmproj-audio-Q8_0.gguf`, `default_reasoning_level: none`, `draft_depth=3`) vs ROCm `llama.cpp` `b1328` `:13328` (`gemma-4-E4B-it-Q4_K_M.gguf`, `mmproj-F16.gguf`, `--spec-draft-model` `n-max 3`, `chat_template_kwargs.enable_thinking=false` so `reason=0`, matched `ptok`), plus live `base-q4-c16` TTS (`reference voice`) on `:13320`.

### Uncached & Warm SSE Streaming Latency (`3` Reps Median)

| Workload | Loom **No-Audio** / **Audio** Uncached | ROCm `b1328` Uncached | Loom Warm | ROCm Warm\* | Loom vs ROCm (Uncached TTFT) | Loom vs ROCm Decode (`tok/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `text_only` (`No-Audio`) | **`38.7 ms`** (`ptok=30`) | `60.3 ms` (`ptok=31`) | `37.1 ms` | `42.7 ms` | **`1.56×` faster** | **`90.8`** vs `41.4` (**`2.19×`**) |
| `long_decode_200` (`No-Audio`) | **`45.5 ms`** (`ctok=123`) | `61.9 ms` (`ctok=123`) | `37.6 ms` | `43.6 ms` | **`1.36×` faster** | **`87.3`** vs `55.7` (**`1.57×`**) |
| `vision_800x600` (`No-Audio`) | **`214.4 ms`** (`ptok=248`) | `311.2 ms` (`ptok=250`) | `178.4 ms` | `58.9 ms` | **`1.45×` faster** | **`86.7`** vs `52.4` (**`1.65×`**) |
| `cascaded_stt_5s` (`+11.6 ms` STT) | **`56.1 ms`** | `79.9 ms` | `40.7 ms` | `41.6 ms` | **`1.42×` faster** | **`95.6`** vs `46.7` (**`2.05×`**) |
| `cascaded_stt_img_5s` (`No-Audio` turn) | **`226.8 ms`** (`ptok=272`) | `328.5 ms` (`ptok=272`) | `182.2 ms` | `60.5 ms` | **`1.45×` faster** | **`91.8`** vs `53.7` (**`1.71×`**) |
| `audio_1s` (`Audio`) | **`50.2 ms`** (`ptok=49`) | `148.5 ms` (`ptok=48`) | `47.4 ms` | `42.1 ms` | **`2.96×` faster** | **`103.0`** vs `40.1` (**`2.57×`**) |
| `audio_2s` (`Audio`) | **`66.6 ms`** (`ptok=73`) | `231.3 ms` (`ptok=73`) | `60.9 ms` | `46.1 ms` | **`3.47×` faster** | **`84.7`** vs `42.8` (**`1.98×`**) |
| `audio_5s` (`Audio`) | **`97.5 ms`** (`ptok=174`) | `196.7 ms` (`ptok=149`) | `95.4 ms` | `49.4 ms` | **`2.02×` faster** | **`50.3`** / `112.1` vs `47.0` |
| `audio_10s` (`Audio`) | **`179.3 ms`** (`ptok=273`) | `264.0 ms` (`ptok=274`) | `172.1 ms` | `54.5 ms` | **`1.47×` faster** | **`98.4`** vs `53.5` (**`1.84×`**) |
| `img_plus_aud_2s` (`Audio`) | **`277.0 ms`** (`ptok=305`) | `405.4 ms` (`ptok=305`) | `234.0 ms` | `58.8 ms` | **`1.46×` faster** | **`70.2`** vs `53.9` (**`1.30×`**) |
| `img_plus_aud_5s` (`Audio` turn) | **`285.6 ms`** (`ptok=404`) | `443.7 ms` (`ptok=379`) | `268.4 ms` | `62.7 ms` | **`1.55×` faster** | **`134.0`** vs `52.7` (**`2.54×`**) |
| `img_plus_aud_10s` (`Audio`) | **`294.8 ms`** (`ptok=505`) | `514.5 ms` (`ptok=504`) | `280.7 ms` | `74.7 ms` | **`1.75×` faster** | **`118.8`** vs `52.9` (**`2.25×`**) |
| `padded_4s` untrimmed → VAD-trimmed | `65.5 → 62.3 ms` | `181.2 → 137.2 ms` | `66.5 → 62.5` | `46.3 → 43.4` | **`2.91×` / `2.20×`** | ROCm saved `-44.0 ms` via trim |

*\*ROCm `llama-server` caches identical repeated multimodal image/audio embeddings across byte-identical requests (`58.8–74.7 ms` warm), whereas real doorbell turns always carry fresh frames & fresh audio (making **uncached** the real-world comparison).*

### Concurrent Overlap with Live `base-q4-c16` TTS (`:13320`, `reference voice`, `3` Reps Median)

| Cell | LLM TTFT | LLM Decode | TTS TTFA | TTS RTF | `min_margin` (`hold=0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Loom No-Audio** (`cascaded_stt_img_5s`) | **`373.5 ms`** | **`46.96 tok/s`** | `102.1 ms` | **`3.81×`** | `+62.4 ms` |
| **Loom Audio** (`img_plus_aud_5s`) | **`479.2 ms`** | **`60.27 tok/s`** | `101.0 ms` | **`3.64×`** | **`+70.1 ms`** |
| **ROCm No-Audio** (`cascaded_stt_img_5s`) | `603.8 ms` | `28.55 tok/s` | `90.7 ms` | `2.91×` | `+76.2 ms` |
| **ROCm Audio** (`img_plus_aud_5s`) | `948.6 ms` | `33.87 tok/s` | `77.6 ms` | `3.64×` | `+80.3 ms` |

### 4-Way Quality Suites 1–4 Summary

| Suite | Loom **No-Audio** | Loom **Audio (`OPT_LEVEL=9`)** | ROCm **No-Audio** | ROCm **Audio (`mmproj-F16`)** |
| --- | --- | --- | --- | --- |
| **Suite 1 (`n=19` real clips)** | `sp=10/10`, `ns=9/9`, `627.5 ms` | `sp=9/10`, `ns=5/9`, **`400.6 ms`** | `sp=10/10`, `ns=9/9`, `707.8 ms` | `sp=9/10`, **`ns=8/9`**, `704.1 ms` |
| **Suite 2 `dog_bark`** | Hallucinated text (`'wow, are youidding?'`) | **Accurate (`"dog barking"`)** | Hallucinated text | Missed (`"exclamation of surprise"`) |
| **Suite 2 `truck_idle`** | Empty (`""`) | **Accurate (`"car engine running"`)** | Empty (`""`) | **Accurate (`"car engine running"`)** |
| **Suite 4 (`n=20` clean/`+3 dB`, `concierge_system.md`)** | `508.5 ms` (`end=8`, `leaks=4`) | **`373.6 ms`** (`end=5`, `leaks=5`) | `803.4 ms` (`end=7`, `leaks=4`) | `854.1 ms` (`end=8`, `leaks=2`) |

*(Honest note: ROCm `mmproj-F16` scored stricter `NO_SPEECH` phrasing `8/9` vs Loom `OPT_LEVEL=9` `5/9` on Suite 1, while Loom accurately named dog barking on Suite 2 where ROCm F16 misclassified it. Synthetic tone clips in Suite 2 fooled both engines. Suite 4 `notify=0` on all 4 arms is due to bare `notify_occupants(...)` formatting in `concierge_system.md` vs `extract_inline_tool_calls`.)*

### Full End-to-End Doorbell Pipeline (`run_e2e_doorbell_bench.py`, Live `home-voice-agent:0.1.0`)

Executed via `podman run --rm --network=host --userns=keep-id` against live `:13320` (`base-q4-c16` + Granite) and live `:13321` (`OPT_LEVEL=9` `gemma4a`), `warmup=1`, `reps=2`:

| Full E2E Doorbell Metric | Loom **No-Audio** | Loom **Audio + VAD Trim** | Delta |
| --- | ---: | ---: | ---: |
| Porch JPEG prefill | `385.36 ms` | **`379.45 ms`** | `-5.91 ms` |
| Granite STT (gating/audit) | `12.50 ms` (`WER=0.11`) | `12.66 ms` (`WER=0.11`) | identical |
| VLM TTFT | **`52.26 ms`** | `86.46 ms` | `+34.20 ms` |
| VLM decode | **`54.73 tok/s`** | `50.34 tok/s` | `-4.39 tok/s` |
| Parallel `notify_occupants` | **`686.89 ms`** | `795.61 ms` | `+108.72 ms` |
| Streaming `base-q4-c16` TTS-1st | `78.84 ms` (`RTF=0.24` / `4.17× RT`) | **`78.22 ms`** (`RTF=0.23` / `4.35× RT`) | identical |
| **True E2E turn (excl / incl `470 ms` silence)** | **`243.19 / 713.18 ms`** | **`422.06 / 892.06 ms`** | **`+178.87 ms`** |

---

## 9. 6-Loop Live-Stack Optimization Sprint (`Loop 0 → Loop 6`)

All six iterative optimization loops completed against the live Strix Halo stack (`:13320` `qwen3-tts-loom` + Granite CTC, `:13321` `gemma4-e4b-audio-loom`, `:8189` `home-voice-agent:0.1.0`), with every GPU run serialized under a shared lock and every decision backed by measured before/after metrics.

### Loop-by-Loop Progression Table

| Loop | Target & Change | Repo / Commit | Key Metric Before → After | Decision |
| --- | --- | --- | --- | --- |
| **Loop 0** | Locked baseline (`OPT_LEVEL=9` + `base-q4-c16`) | `a59ac7a` / `e5c4c37` | `audio_vad` E2E **`422.06 ms`** (p95 `651.54`), `notify` **`795.61 ms`** (p95 `1,334.45`), `prefill` `379.45 ms` (`1,860` ptok), `TTFT` `86.46 ms`, wall `22.87 s` | baseline |
| **Loop 1** | Overlap `_build_audio_input_part` + Granite STT via `asyncio.gather` + spoken-first ordering rule in `prompts/concierge_system.md` | `home-voice-agent` | E2E `422.06 →` **`314.33 ms`** (**`-107.73 ms`, `-25.5%`**); `notify` `795.61 →` **`674.23 ms`** (p95 `1,334.45 → 1,082.60 ms`); `TTFT` `86.46 → 81.02 ms` *(surfaced `1,928`-ptok prefill cliff: `379 → 831 ms`)* | **KEEP** |
| **Loop 2** | `gemma4a` 2-second (`50`-token) audio bucket-cliff snap (`pad_ms=200 → 100`, `snap_bucket_ms=2000`, pure silence padding only) | `home-voice-agent` | `padded_4s` `112 → 62 ptok`; E2E `314.33 →` **`298.40 ms`** (**`-123.66 ms` vs L0**, p95 **`407.43 ms`**); `TTFT` `80.30 ms`; `decode` `53.13 tok/s` | **KEEP** |
| **Loop 3** | Full `completion_spin_ns` bracket on `:13320` & `:13321`: `(0,500k)`, `(200k,200k)`, `(500k,500k)`, `(2M,500k)`, `(2M,1M)`, `(2M,2M)`, `(4M,2M)` | live systemd units | Winner **`(2000000, 1000000)`**: solo `113.4 →` **`124.91 tok/s`**, conc LLM `58.80 →` **`61.13 tok/s`** (`+4.0%` vs same-run anchor), conc TTS `99.2 ms / 3.67× / 68.3 ms` → **`93.9 ms / 3.90× / 77.2 ms`** | **KEEP_NEW** |
| **Loop 4a** | `gemma4a` exact `siluf` vs `approximate::siluf` on `4096×1024_silu_h16` | `gemma4-e4b-audio-loom` | `ambient_NO_SPEECH` `5/9 → 6/9` (`+1`), `real_speech` `9/10`, **but** `up_4096` `+0.318 ms` raw (`~+0.18 ms` net, total `9.527 ms` — exceeds `+0.15 ms` budget) | **REVERT** |
| **Loop 4b** | `gemma4a` `q8v3_qkv_bn64_1024`: drop 3 duplicate `w*_s` descriptors + uniform `proj` epilogue branch | `gemma4-e4b-audio-loom` **`30ee043`** | `priv_mem` `64 B →` **`0 B`** (`0 B` spills/reload across all 8 `q8v3` kernels!); `qkv_bn64` `0.795 →` **`0.745 ms`** (`-6.3%`); `conformer_mm` `6.019 →` **`5.847 ms`**; **6-rep warm HAL `5 s`: `8.489/8.397 → 8.183 ms` (`3.79×` vs ROCm `b1328` warm `31.0 ms`)**; linked `loom-test` `3/3` PASS; Suite 1 `9/10, 5/9` | **KEEP & LIVE** |
| **Loop 5** | `qwen3-tts-loom` opt-in Code Predictor 5L `Q4_1-32` (`base-q4-c16-p4`, `tts.weight_quant=4`; `lm_head`/MTP/`codec_head` kept `Q8-32`) | `qwen3-tts-loom` **`fd0fb3b`** (`perf/predictor-q4`) | Weights `2,348.8 →` **`2,314.4 MB`** (`-32.8 MiB`); `0 B` priv/spills all 8 kernels; canon WER **`0.0000`** (`11/11`, `62.4 ms / 5.37×`); real WER `0.0354 →` **`0.0319`** (`n=21`); ABBA conc LLM `59.75 →` **`63.99 tok/s`** (`+7.1%`), TTS RTF `4.654× →` **`5.030×`** (`+8.1%`); live 10/10 gate **`85.3 ms` min margin, `clip=0`** | **PROMOTED LIVE** |
| **Loop 6** | Tighten `prompts/concierge_system.md` (`6,030 → 4,184` chars, keeping every rule + spoken-first ordering) + real `CONCIERGE_TOOLS` Suite 4 + bare tool-name safety test | `home-voice-agent` | `prefill_prompt_tokens` `1,928 →` **`1,562`**, cold `prefill` `843.05 →` **`382.97 ms`** (**`-460.1 ms` cliff eliminated!**); **E2E `262.18 ms`** (p95 **`465.38 ms`**), **`notify` `551.55 ms`** (p95 **`680.75 ms`**), **`wall` `16.38 s`** (`-28.4%` vs L0) | **KEEP & LIVE** |

### Final Live Stack Measurements (Post-Loop 6, Uncontended GPU)

#### End-to-End Doorbell Pipeline (`run_e2e_doorbell_bench.py`, `warmup=1`, `reps=2`)

| Metric | Loop 0 `audio_vad` | **Loop 6 `audio_vad`** | Delta vs L0 | **Loop 6 `no_audio`** | Audio vs No-Audio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill prompt tokens | `1,860` | **`1,562`** | `-298 ptok` | `1,562` | identical |
| Cold multimodal prefill (med / p95) | `379.45 / 430.75 ms` | **`382.97 / 429.79 ms`** | cliff fixed (`-460 ms` vs L2) | `394.91 / 472.72 ms` | **`-11.94 ms`** |
| LLM TTFT (med / p95) | `86.46 / 122.31 ms` | **`78.39 / 112.06 ms`** | **`-8.07 ms`** | `51.48 / 61.03 ms` | `+26.91 ms` |
| Parallel `notify_occupants` (med / p95) | `795.61 / 1,334.45 ms` | **`551.55 / 680.75 ms`** | **`-244.06 ms` (`-30.7%`)** | `660.88 / 728.06 ms` | **`-109.33 ms` faster** |
| Streaming TTS 1st chunk (med / p95) | `78.22 / 174.31 ms` | **`76.59 / 156.91 ms`** | `-1.63 ms` | `74.60 / 180.09 ms` | `+1.99 ms` |
| **True E2E turn excl. silence (med / p95)** | `422.06 / 651.54 ms` | **`262.18 / 465.38 ms`** | **`-159.88 ms` (`-37.9%`)** | `226.62 / 410.02 ms` | **`+35.56 ms`** *(was `+178.9 ms`!)* |
| **True E2E turn incl. `470 ms` silence (med / p95)** | `892.06 / 1,121.54 ms` | **`732.17 / 935.38 ms`** | **`-159.89 ms` (`-17.9%`)** | `696.62 / 880.02 ms` | `+35.55 ms` |
| Timed wall (8 sessions / 16 turns) | `22.87 s` | **`16.38 s`** | **`-6.49 s` (`-28.4%`)** | `19.64 s` | **`-3.26 s` faster** |
| Warm greeting cache (`3.44 s` audio) | `115.39 / 911.12 ms` | **`63.47 / 657.76 ms`** | **`-45.0%` / `-27.8%`** | `62.44 / 654.33 ms` | identical |
| Functional checks | `6 / 2 / 16 / true` | **`6 / 2 / 16 / true`** | intact | `6 / 2 / 16 / true` | identical |

#### Live Concurrent TTS (`base-q4-c16-p4`) + Gemma Audio `img_plus_aud_5s` (`8.183 ms`, `4` Reps)

- **LLM TTFT (cold uncached `img+aud_5s`):** **`422.4 ms`** *(down `-56.8 ms` vs pre-sprint `479.2 ms`; `2.25×` faster than ROCm `b1328` Audio `948.6 ms`)*
- **LLM Decode:** **`69.45 tok/s` median** (`67.18–69.81 tok/s`; **`+15.2%`** vs pre-sprint `60.27 tok/s`, **`+105%`** vs ROCm `b1328` Audio `33.87 tok/s`)
- **TTS TTFA / RTF / Margin:** **`94.0 ms` / `4.346×` RT / `85.3 ms` min margin** on `4/4` runs, `clip=0`

#### Suite 1 (`n=19`) & Suite 4 (`n=10` Clean Canonical with Real `CONCIERGE_TOOLS` Schema)

- **Suite 1 (`n=19` real clips):** `real_speech=9/10`, `ambient_NO_SPEECH=5/9` *(unchanged vs `OPT_LEVEL=9` baseline)*.
- **Suite 4 (`n=10` clean canonical, real `CONCIERGE_TOOLS` schema):**
  - **Cascaded:** `notify=9/10`, `end=6/10`, `urgent=0/1`, `leaks=0`, `raw_leaks=0`, `E2E=535.3 ms`.
  - **Native Audio:** `notify=9/10`, `end=5/10`, `urgent=0/1`, **`leaks=0`** (`raw_leaks=1`, cleanly stripped by `sanitize_tts_text`), **`E2E=397.4 ms` (`-137.9 ms` faster than cascaded)**, `TTFT=78.5 ms`.
  - *Honest caveats:* (1) `urgent_water` originally omitted `urgent: true` (`0/1` on both arms); resolved in the Phase 1 follow-up below (**`40/40`** across clean + `noisy3db`). (2) `gemma4a` `ambient_NO_SPEECH` remains `5/9` vs ROCm `mmproj-F16` `8/9`; exact `siluf` recovers `6/9` at `~+0.18 ms` net on `up_4096`. (3) A `~1,920`-token prefill cliff doubled cold multimodal prefill (`379 → 843 ms`) when the prompt grew from `1,860 → 1,928` tokens; tightening to `1,562`–`1,733` tokens permanently resolved it.

---

## 10. Phase 1 Closeout: `urgent: true` (`40/40`), `noisy3db` Suite 4, & VAD `END_SILENCE_MS` / EOU Replay

### A. `urgent: true` Fix & Full Suite 4 (`n=20`: `10` Clean + `10` `noisy3db` × `2` Arms)

Root cause: `CONCIERGE_TOOLS`'s `urgent` description opened with `"Omit unless true."`, and the urgent bullet in `prompts/concierge_system.md` lacked a concrete inline JSON pattern — so `gemma-4-E4B-it` dropped `"urgent": true` on cascaded (and intermittently on audio) `urgent_water` turns.

Minimal fix (`C_jsonex`): updated `src/home_voice_agent/prompts.py` (`urgent` description now says `"Always set true ... otherwise omit or set false"`) and added one inline JSON example (`{"name":"notify_occupants","parameters":{"purpose":"burst water pipe","urgent":true}}`) inside the urgent bullet of `prompts/concierge_system.md` (`4,184 → 4,275` chars; rejected an alternative `"never call notify_occupants"` wording that dropped `notify` to `2/10` and a param-only variant that dropped cascaded `notify` to `8/10`).

| Variant / Arm / Condition | `notify` | `end` | `urgent` TP | `urgent` FP | Leaks | Max `ptok` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_base` screen (`urgent_water` only) | — | — | `2/4` *(casc `0/2`, aud `2/2`)* | — | — | `1,560 / 1,702` |
| `B_schema` screen (`urgent_water` only) | — | — | `1/4` *(casc `0/2`, aud `1/2`)* | — | — | `1,560 / 1,702` |
| **`C_jsonex` Cascaded — clean** | **`10/10`** | **`10/10`** | **`1/1`** | **`0/9`** | **`0`** | `1,591` |
| **`C_jsonex` Cascaded — `noisy3db`** | **`10/10`** | **`10/10`** | **`1/1`** | **`0/9`** | **`0`** | `1,591` |
| **`C_jsonex` Native Audio — clean** | **`10/10`** | **`10/10`** | **`1/1`** | **`0/9`** | **`0`** | `1,733` |
| **`C_jsonex` Native Audio — `noisy3db`** | **`10/10`** | **`10/10`** | **`1/1`** | **`0/9`** | **`0`** | `1,733` |

*(All 40 evaluations passed with `max_ptok=1,733`, safely below the `~1,920`-token prefill cliff.)*

### B. Silero VAD v5 + Granite CTC `END_SILENCE_MS` / `speculative_eou` Pareto Replay (`n=25` Clips)

Replayed real `assets/silero_vad_v5.onnx` (`threshold=0.45`) and live `granite-speech-5.0-470m-turboctc` (`:13320`) across `25` clips (`10` real porch speech + `9` canonical + `6` E2E PCM clips). Granite emitted terminal punctuation (`.!?`) on `16/16` probed transcripts, which let `HeuristicEndOfUtterancePolicy` trigger early commits — including on short opening sentences like `"Amazon delivery here."` followed by a pause before `"I left a package by the front door."`.

| Config | Total Splits (`25` clips) | New Splits vs `end=470` | Early Commits | Avg Delta vs `470` | Med Delta vs `470` | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`end=470` (safe default)** | **`2/25`**\*\* | `0` | `0/25` | `0.0 ms` | `0.0 ms` | **KEEP DEFAULT** |
| `end=380` | `4/25` | `+2` | `0/25` | `-100.0 ms` | `-100.0 ms` | Rejected (`canon_amazon_drop`, `canon_solicitor_solar`) |
| `end=350` | `4/25` | `+2` | `0/25` | `-120.0 ms` | `-120.0 ms` | Rejected |
| `end=320` | `5/25` | `+3` | `0/25` | `-160.0 ms` | `-160.0 ms` | Rejected (`+urgent_water_barge_in`) |
| `end=280` | `6/25` | `+4` | `0/25` | `-200.0 ms` | `-200.0 ms` | Rejected (`+fast_amazon_drop`) |
| `end=470 + spec160` | `8/25` | `+6` | `8/25` | `-232.7 ms` | `-320.0 ms` | Rejected |
| `end=470 + spec200` | `6/25` | `+4` | `10/25` | `-215.4 ms` | `-280.0 ms` | Rejected |
| `end=470 + spec240` | `3/25` | `+1` | `13/25` | `-195.0 ms` | `-240.0 ms` | Rejected (`+fast_amazon_drop` at `1,880 ms`) |

*\*\*`real_sp_db_vis_010` and `039` naturally contain `> 470 ms` pauses between sentences/speakers; `0/15` canonical and E2E single-turn clips split at `end=470`. Follow-up lever: add a `~300 ms` pause gate + carrier-opener continuation suppression to `eou.py` before enabling `SPECULATIVE_EOU_ENABLED=true`.*
