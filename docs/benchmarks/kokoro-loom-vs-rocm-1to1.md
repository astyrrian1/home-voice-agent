# Controlled 1:1 Benchmark: AMD HRX Loom vs. ROCm (`Kokoro-82M` + `Gemma-4-E4B-it` + `Granite-470M`)

<!-- benchmark-meta
benchmark_id: kokoro-loom-vs-rocm-1to1
status: historical-study
generated_at: 2026-12-30T18:01:06Z
hardware: AMD Strix Halo (gfx1151, 124 GiB unified RAM)
runtime_invariant: loom-serve PR A+B vs PyTorch ROCm + llama-server
raw_json: kokoro-loom-vs-rocm-1to1.json
harness: scripts/bench_kokoro_loom_vs_rocm_e2e.py
-->

**Platform:** AMD Ryzen AI Max+ 395 w/ Radeon 8060S Graphics (`gfx1151`, 124 GiB unified memory, Linux `7.3.4+rex-amd64`, `power_dpm_force_performance_level=auto`, `loom-serve` PR A+B binary, PyTorch ROCm `2.14.1+debian`, `llama-server 0.6.0` build `11429`)  
**Reproducible Runner:** [`scripts/bench_kokoro_loom_vs_rocm_e2e.py`](../../scripts/bench_kokoro_loom_vs_rocm_e2e.py) + [`scripts/rocm_kokoro_granite_server.py`](../../scripts/rocm_kokoro_granite_server.py)  
**Machine-Readable Receipt:** [`kokoro-loom-vs-rocm-1to1.json`](kokoro-loom-vs-rocm-1to1.json) (`2026-12-30T18:01:06Z`)

---

## Experimental Controls

1. **1:1 Model & Checkpoint Parity on Every Slot:**
   - **STT:** `ibm-granite/granite-speech-5.0-470m-turboctc` (Loom `granite-speech-loom` rev `953a701` on `:13320` vs. PyTorch ROCm BF16 on `:13330`).
   - **VLM/LLM:** `google/gemma-4-E4B-it` (`gemma-4-E4B-it-Q4_K_M.gguf` + `mmproj-F16.gguf` + `gemma-4-E4B-it-assistant.Q8_0.gguf` speculative drafter with `draft_depth=3`, `ctx=16384`, `slots=2`, `temperature=0.0`, single-call `max_completion_tokens=72` vision prefill on both engines) on HRX Loom PR A+B `:13321` vs. `llama-server` ROCm `:13331`.
   - **TTS:** `hexgrad/Kokoro-82M` (exact same `kokoro-v1_0.pth` + voice packs, **`bm_george` at `1.0×`** for E2E parity, raw 24 kHz int16 PCM over loopback HTTP) on `kokoro-tts-loom` **`generator-conv` (`62c10b4` / `7056cb2a`)** and **`prefetch` (`2e51337` / `43a65862`)** vs. PyTorch ROCm BF16 (`MIOPEN_FIND_MODE=FAST`, FP32 `stft.inverse()` guard, `X-Compute-Ms` GPU compute header).
2. **Strict GPU Mutual Exclusion & Block Alternation:**
   - All Loom, Frigate VLM, voice agent, and perimeter agent services are stopped before each run so only ONE stack runs on `gfx1151` per block, and all services are restored afterward.
   - Block order alternates on every round (`fwd` / `rev`) to cancel thermal and clock drift (`gpu_edge_temp_c`: `29.0 °C` start → `38.0 °C` end).
3. **Identical Prompts, Tools & Inputs:**
   - Generic repository [`prompts/concierge_system.md`](../../prompts/concierge_system.md) (`LOCAL_PROMPTS_DIR` empty), identical `CONCIERGE_TOOLS`, identical `1024×576` deterministic JPEG (`15,295 B`), and identical 6 pre-synthesized 16 kHz visitor PCM clips.

---

## 1. Controlled Isolated TTS Matrix (`N=5` Alternating Blocks × 8 Canonical Phrases = `40` Samples/Cell)

| Voice / Speed | Runtime / Build | Median TTFA | Median Total | p95 Total | Pure GPU Compute | Throughput | Speedup (`genconv` vs. ROCm) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`bm_george` `1.0×`** | **HRX Loom `generator-conv` (`7056cb2a`)** | **44.08 ms** | **60.61 ms** | **88.58 ms** | — | **83.6× RT** | **`4.15×` TTFA / `3.02×` total** |
| **`bm_george` `1.0×`** | HRX Loom `prefetch` (`43a65862`) | 47.49 ms | 65.41 ms | 93.77 ms | — | 78.7× RT | `3.85×` TTFA / `2.80×` total |
| **`bm_george` `1.0×`** | PyTorch ROCm BF16 (`MIOPEN_FIND_MODE=FAST`) | 182.81 ms | 183.08 ms | 408.23 ms | 180.39 ms | 24.8× RT | *baseline* |
| **`bm_george` `1.2×`** | **HRX Loom `generator-conv` (`7056cb2a`)** | **42.54 ms** | **56.94 ms** | **82.45 ms** | — | **79.2× RT** | **`4.03×` TTFA / `3.01×` total** |
| **`bm_george` `1.2×`** | HRX Loom `prefetch` (`43a65862`) | 45.27 ms | 58.71 ms | 90.78 ms | — | 74.0× RT | `3.78×` TTFA / `2.92×` total |
| **`bm_george` `1.2×`** | PyTorch ROCm BF16 (`MIOPEN_FIND_MODE=FAST`) | 171.26 ms | 171.49 ms | 431.04 ms | 169.40 ms | 21.6× RT | *baseline* |
| **`am_onyx` `1.05×`** | **HRX Loom `generator-conv` (`7056cb2a`)** | **42.02 ms** | **56.79 ms** | **83.01 ms** | — | **82.0× RT** | **`3.85×` TTFA / `2.85×` total** |
| **`am_onyx` `1.05×`** | HRX Loom `prefetch` (`43a65862`) | 46.13 ms | 61.47 ms | 88.71 ms | — | 75.3× RT | `3.51×` TTFA / `2.64×` total |
| **`am_onyx` `1.05×`** | PyTorch ROCm BF16 (`MIOPEN_FIND_MODE=FAST`) | 161.86 ms | 162.06 ms | 408.57 ms | 159.94 ms | 22.5× RT | *baseline* |

- **Bit-exact Loom parity (`generator-conv` vs. `prefetch`):** **`24 / 24`** exact byte match (`min_cosine = 1.000000`, `max_abs_diff = 0 / 32768`, `prefetch_vs_rocm_median_dur_diff_s = 0.113`).
- **`generator-conv` vs. `prefetch`:** faster on every voice/speed cell (`+4.9%–8.9%` RT throughput, `2.7–4.1 ms` lower TTFA, `3.0–5.7 ms` lower p95 total).

---

## 2. Controlled 1:1 End-to-End 6-Turn Doorbell Benchmark (`N=3` Alternating Blocks, `temp=0.0`, `bm_george` `1.0×`)

| Metric / Turn | **Loom `genconv` (`1.0×`)** | Loom `prefetch` (`1.0×`) | **ROCm `Kokoro BF16` (`1.0×`, All-3 Med)** | Speedup (`genconv` vs. ROCm) |
| :--- | ---: | ---: | ---: | :--- |
| **1024×576 Vision Prefill (`max_completion_tokens=72`)** | **497.3 ms** | 502.1 ms | 730.4 ms | **`1.47×` faster** *(vs. old 2-call Loom `812.5 ms`: `1.63×`)* |
| **Median STT (`Granite-470M` `953a701`)** | **11.1 ms** | 11.4 ms | 20.8 ms | **`1.87×` faster** *(vs. old Loom `24.0 ms`: `2.16×`)* |
| **Median 1-Step LLM TTFT** | **49.5 ms** | 51.0 ms | 108.4 ms | **`2.19×` faster** |
| **T1** Greeting + name (`fa` / `tot`) | **289.1 / 291.5 ms** *(37 ch)* | 277.9 / 281.3 ms *(37 ch)* | 452.7 / 453.1 ms *(45 ch)* | **`1.57×` `fa` / `1.55×` `tot`** |
| **T2** Identity (`"I'm the house manager."`, 22 ch) | **160.2 / 162.1 ms** | 164.7 / 167.6 ms | 414.4 / 414.8 ms | **`2.59×` `fa` / `2.56×` `tot`** |
| **T3** FedEx delivery (`notify_occupants` `3/3`, 2-step) | **602.0 / 975.6 ms** *(130 ch)* | 628.8 / 1,008.4 ms *(130 ch)* | 1,400.0 / 3,513.2 ms *(133 ch)* | **`2.33×` `fa` / `3.60×` `tot`** |
| **T4** Post-notify small talk (`fa` / `tot`) | **398.9 / 435.2 ms** *(54 ch)* | 425.7 / 468.1 ms *(54 ch)* | 524.9 / 746.8 ms *(66 ch)* | **`1.32×` `fa` / `1.72×` `tot`** |
| **T5** Follow-up question (`fa` / `tot`) | **483.0 / 795.2 ms** *(132 ch)* | 498.9 / 808.8 ms *(132 ch)* | 2,613.0 / 3,037.7 ms *(139 ch)* | **`5.41×` `fa` / `3.82×` `tot`** |
| **T6** Farewell (`fa` / `tot`, 36 ch) | 302.8 / 334.7 ms (`end 0/3`\*) | 309.4 / 342.9 ms (`end 0/3`\*) | 804.5 / 805.1 ms (`end 3/3`) | *(step-count mismatch\*)* |
| **`s1` Matched 1-Step Median (T1, T2, T4, T5)** | **344.0 ms** | 351.8 ms | 488.8 ms | **`1.42×` faster** |
| **Round 2 Cleanest Zero-Stall Median (`fa`)** | **351.7 ms** | 363.2 ms | 590.9 ms | **`1.68×` faster** |
| **All-6 Median First Audio (`fa`)** | **350.9 ms** | 367.5 ms | 664.7 ms | **`1.89×` faster** |
| **All-6 Median Full-Turn Completion (`tot`)** | **384.9 ms** | 405.5 ms | 776.0 ms | **`2.02×` faster** |

### Parity & Fairness Disclosures

- **\*`T6_farewell` `end_session` shift:** Both Loom stacks produced the exact same farewell text as ROCm (`"You too, Alex. Have a wonderful day!"`), but returned it in **1 step (`end=0/3`)** instead of calling `end_session` (`end=3/3`, 2 steps on ROCm and prior 2-call Loom). Use the **matched 1-step `s1` median (`344.0 ms` vs. `488.8 ms`, `1.42×`)** and the **matched 2-step `T3` `notify_occupants` `3/3` turn (`602.0 / 975.6 ms` vs. `1,400.0 / 3,513.2 ms`, `2.33×` `fa` / `3.60×` `tot`)** for strictly identical step-count comparisons.
- **Vision prefill trade-off (`max_completion_tokens=1` vs. `72`):** Prior run with `max_completion_tokens=1` hit `268.9 ms` vision prefill (and `321.3 ms` all-6 median `fa`), while `max_completion_tokens=72` produces a complete `SCENE:` visual summary in `497.3 ms` (still `1.47×` faster than ROCm's `730.4 ms` and `1.63×` faster than the prior 2-call Loom `812.5 ms`).
- **T3 STT token:** Both Loom (`953a701`) and ROCm transcribed `"FedEx"` as `"Fedech"`; all three stacks still fired `notify_occupants` **`3/3`**.
