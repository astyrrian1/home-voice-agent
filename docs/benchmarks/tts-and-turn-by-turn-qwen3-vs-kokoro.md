# Controlled Turn-by-Turn Performance Benchmark: `Kokoro-82M` vs. `Qwen3-TTS-12Hz-0.6B` on AMD HRX Loom vs. PyTorch ROCm

<!-- benchmark-meta
benchmark_id: tts-and-turn-by-turn-qwen3-vs-kokoro
status: historical-study
generated_at: 2026-12-30
hardware: AMD Strix Halo (gfx1151, 124 GiB unified RAM)
runtime_invariant: legacy split loom-serve vs PyTorch ROCm
raw_json: tts-and-turn-by-turn-qwen3-vs-kokoro.json
harness: scripts/bench_kokoro_loom_vs_rocm_e2e.py
-->

**Platform:** AMD Ryzen AI Max+ 395 w/ Radeon 8060S Graphics (`gfx1151`, 124 GiB unified memory, Linux kernel `7.3.4+rex-amd64`, `power_dpm_force_performance_level=auto`, PyTorch ROCm `2.14.1+debian` / `2.15.0+rocm10.1.0`, `hrx-loom 0.3.1.dev0`)  
**Machine-Readable Receipts:** [`tts-and-turn-by-turn-qwen3-vs-kokoro.json`](tts-and-turn-by-turn-qwen3-vs-kokoro.json)  
**Controlled 1:1 Kokoro Loom vs. ROCm E2E Study (Latest `prefetch`):** [`kokoro-loom-vs-rocm-1to1.md`](kokoro-loom-vs-rocm-1to1.md)  
**Companion Power-Mode Study:** [`e2e-loom-vs-legacy-power-modes.md`](e2e-loom-vs-legacy-power-modes.md)

---

## Experimental Controls & Fairness Notes

To prevent skew from cold-shape compilation, thermal drift, speed mismatch, or LLM sampling variance, this study enforces:

1. **Speed Parity (`1.0×` vs. `1.0×`) + Production Speed (`1.2×`):** Every TTS and E2E comparison includes a strict **`1.0×` parity** row alongside the **`1.2×`** production Kokoro setting (since `Qwen3-TTS` runs at `1.0×`).
2. **Repeated Block-Alternated Trials:**
   - **Isolated TTS:** `N=5` timed repeats per utterance across 8 identical doorbell phrases (`30–112` chars), alternating cell order on every round (`fwd` / `rev`) after full warmup, reporting **median** and **p95** (max of 5).
   - **End-to-End 6-Turn Conversation:** `N=3` block-alternated rounds with **`temperature=0.0`**, identical pre-synthesized 16 kHz visitor WAV clips, and a deterministic **`1024×576` JPEG (`15,295 B`)** vision prefill on every session. All 3 profiles matched **3/3** on `notify_occupants` (T3), **3/3** on `end_session` (T6), and identical reply lengths (`68 / 60 / 151–152 / 73 / 95–97 / 40` chars).
3. **Cold vs. Warm MIOpen Disclosure:** PyTorch ROCm `Kokoro-82M` is reported separately for **default MIOpen (`NORMAL` find mode, cold shapes)**, **`MIOPEN_FIND_MODE=FAST` cold unseen shapes**, and **`MIOPEN_FIND_MODE=FAST` warm cached shapes (`N=5`)**.
4. **Known Residual Differences (Transparently Disclosed):**
   - **Transport:** Loom (`:13320`, `:13323`) and CPU ONNX (`:13322`) include loopback HTTP + JSON + PCM serialization (~1–2 ms); PyTorch ROCm runs in-process without HTTP.
   - **G2P:** `kokoro-tts-loom` uses compiled `en_g2p.loom` inside the timed HTTP call; PyTorch ROCm `Kokoro-82M` used `EspeakG2P` timed separately (`0.11 ms` median, negligible).
   - **Streaming vs. Clause-Level TTFA:** `Qwen3-TTS` streams 8-frame vocoder blocks (`TTFA` = Block 1); `kokoro-tts-loom` splits multi-sentence inputs on `.` (so 2-sentence inputs `u3`/`u7` emit sentence 1 first); PyTorch ROCm `Kokoro-82M` ran whole-utterance in one pass (`TTFA == total`).
   - **HIP-Graphed ROCm `Qwen3-TTS`:** Referenced from the 85 W `balanced` cell of [`e2e-loom-vs-legacy-power-modes.json`](e2e-loom-vs-legacy-power-modes.json) (`PredictorGraph` + `TalkerGraph` + fixed-bucket vocoder) because eager PyTorch `Qwen3-TTS` without HIP graphs runs at `0.54× RT`.

---

## 1. Controlled Isolated TTS Matrix (`N=5` Block-Alternated, `1.0×` Parity + `1.2×` Production)

| Model | Runtime / Configuration | Speed | Median TTFA | Median Total | p95 Total | Median RTF | Speed (`× RT`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`Kokoro-82M`** | **HRX Loom `snake` packed BF16 (`d66473c0`, `:13323`, HTTP)** | `1.2×` | **66.4 ms** | **83.9 ms** | — | 0.0181 | **55.3×** |
| **`Kokoro-82M`** | **HRX Loom `snake` packed BF16 (`d66473c0`, `:13323`, HTTP)** | `1.0×` | **71.8 ms** | **86.3 ms** | — | **0.0172** | **58.3×** |
| **`Kokoro-82M`** | **HRX Loom `wave` packed BF16 (`6294fbf`, `:13323`, HTTP)** | `1.2×` | 71.5 ms | 84.9 ms | 154.4 ms | 0.0194 | 51.6× |
| **`Kokoro-82M`** | **HRX Loom `wave` packed BF16 (`6294fbf`, `:13323`, HTTP)** | `1.0×` | 78.5 ms | 91.2 ms | 155.0 ms | 0.0187 | 53.3× |
| **`Kokoro-82M`** | PyTorch ROCm BF16* (`MIOPEN_FIND_MODE=FAST`, warm, in-proc) | `1.2×` | 82.2 ms | 82.2 ms | 84.2 ms | 0.0192 | 52.1× |
| **`Kokoro-82M`** | PyTorch ROCm BF16* (`MIOPEN_FIND_MODE=FAST`, warm, in-proc) | `1.0×` | 91.6 ms | 91.6 ms | 94.6 ms | 0.0188 | 53.1× |
| **`Kokoro-82M`** | HRX Loom `channels` packed BF16 (`033a7ae`, `:13323`, HTTP) | `1.2×` | 86.6 ms | 99.5 ms | — | 0.0228 | 43.9× |
| **`Kokoro-82M`** | HRX Loom `channels` packed BF16 (`033a7ae`, `:13323`, HTTP) | `1.0×` | 86.4 ms | 104.8 ms | — | 0.0203 | 49.4× |
| **`Kokoro-82M`** | PyTorch ROCm FP32 (`MIOPEN_FIND_MODE=FAST`, warm, in-proc) | `1.2×` | 109.8 ms | 109.8 ms | 113.2 ms | 0.0266 | 37.6× |
| **`Kokoro-82M`** | PyTorch ROCm FP32 (`MIOPEN_FIND_MODE=FAST`, warm, in-proc) | `1.0×` | 118.9 ms | 118.9 ms | 119.3 ms | 0.0246 | 40.6× |
| **`Kokoro-82M`** | HRX Loom shipped packed BF16 (`8feb061`, `:13323`, HTTP) | `1.2×` | 118.0 ms | 136.5 ms | 277.2 ms | 0.0311 | 32.2× |
| **`Kokoro-82M`** | HRX Loom shipped packed BF16 (`8feb061`, `:13323`, HTTP) | `1.0×` | 125.9 ms | 144.3 ms | 399.3 ms | 0.0290 | 34.4× |
| **`Kokoro-82M`** | PyTorch ROCm FP32 (`MIOPEN_FIND_MODE=FAST`, **cold unseen shape**) | `1.0×` | 152.2 ms | 152.2 ms | — | 0.0328 | 30.5× |
| **`Kokoro-82M`** | CPU ONNX Runtime (`:13322`, HTTP) | `1.0×` | 444.6 ms | 444.8 ms | 534.0 ms | 0.0867 | 11.5× |
| **`Qwen3-TTS-0.6B`** | **HRX Loom (`:13320`, 8-frame stream, HTTP)** | `1.0×` | **483.0 ms** | **4,244.8 ms** | **5,713.4 ms** | 0.9194 | 1.1× |
| **`Qwen3-TTS-0.6B`** | PyTorch ROCm HIP-Graphed (8-frame stream, 85 W ref)† | `1.0×` | 641.9 ms | — | — | **0.6700** | **1.5×** |
| **`Qwen3-TTS-0.6B`** | PyTorch ROCm 2.15 Eager (`MIOPEN_FIND_MODE=FAST`, non-streaming) | `1.0×` | 3,335.2 ms | 3,335.2 ms | — | 0.8749 | 1.14× |
| **`Qwen3-TTS-0.6B`** | PyTorch ROCm 2.15 Eager (default MIOpen `NORMAL`, non-streaming) | `1.0×` | 7,176.0 ms | 7,176.0 ms | — | 1.8565 | 0.54× |
| **`Kokoro-82M`** | PyTorch ROCm FP32 (default MIOpen `NORMAL` find mode, cold) | `1.0×` | 8,184.2 ms | 8,184.2 ms | — | 1.6039 | 0.62× |

*\*PyTorch ROCm BF16 requires a 3-line FP32 guard around `stft.inverse()` (`kokoro/istftnet.py:98`) to avoid PyTorch ROCm's `NotImplementedError: "mul_cuda" not implemented for 'BComplex32'`.*  
*†HIP-graphed 8-frame streaming ROCm `Qwen3-TTS` is from the 85 W `balanced` cell of [`e2e-loom-vs-legacy-power-modes.json`](e2e-loom-vs-legacy-power-modes.json).*

### Key Takeaways from the Controlled Matrix
1. **`Kokoro-82M` vs. `Qwen3-TTS-0.6B` on HRX Loom (`1.0×` strict parity):** `Kokoro-82M` is **3.70× faster on TTFA** (`130.4 ms` vs. `483.0 ms`) and **29.3× faster on total synthesis** (`144.9 ms` vs. `4,244.8 ms`, `33.0× RT` vs. `1.1× RT`).
2. **HRX Loom `channels` (`033a7ae`, 7 cumulative `gfx1151` stages) vs. PyTorch ROCm:** With `build/channels/model.json`, `kokoro-tts-loom` jumped **1.38×** (`144.3 → 104.8 ms` / **`49.4× RT`** at `1.0×`, `136.5 → 99.5 ms` / **`43.9× RT`** at `1.2×`, with `1.000000` cosine parity across all 8 phrases). It now **beats PyTorch ROCm FP32** even over HTTP + compiled G2P (`104.8 ms` vs. `118.9 ms`), **beats in-process PyTorch ROCm BF16 on `1.0×` median TTFA** (`86.4 ms` vs. `91.6 ms`), and sits within **13 ms** of in-process ROCm BF16 total time (`104.8 ms` vs. `91.6 ms`).
3. **Why `MIOPEN_FIND_MODE=FAST` is mandatory on ROCm:** Without it, default MIOpen solver search causes a **53× cold-shape stall** on `Kokoro-82M` (`8,184 ms` → `152.2 ms`) and a **2.15× slowdown** on eager `Qwen3-TTS-0.6B` (`7,176 ms` → `3,335.2 ms`, `0.54× RT` → `1.14× RT`).

---

## 2. Deterministic Turn-by-Turn End-to-End Doorbell Benchmark (`N=3`, `temperature=0.0`, `1024×576` JPEG)

All three profiles ran against live `granite-speech-5.0-470m-turboctc` (`:13320`) + `google/gemma-4-E4B-it` (`:13321` with `X-Loom-Session` KV reuse) + early punctuation/conjunction clause splitting (`extract_ready_clause`).

| Turn | Scenario | STT (ms) | LLM TTFT (ms) | Loom Kokoro `snake` `1.0×` (`fa` / `tot` ms) | Loom Kokoro `snake` `1.2×` (`fa` / `tot` ms) | Loom Kokoro shipped `1.0×` (`fa` / `tot` ms) | Loom Qwen3 `1.0×` (`fa` / `tot` ms) | `1.0×` Speedup vs. Qwen3 (`fa` / `tot`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **T1** | Greeting + name | 22.9 | 52.1 | **263.3 / 339.5** | **278.3 / 341.7** | 338.5 / 484.4 | 808.4 / 4,028.0 | **3.07× / 11.86×** |
| **T2** | Identity question | 23.6 | 52.4 | **228.4 / 281.0** | **227.1 / 275.0** | 255.5 / 333.0 | 639.6 / 3,787.2 | **2.80× / 13.48×** |
| **T3** | Delivery (`notify_occupants` `3/3`, 2-step) | 22.2 | 338.1 | **732.0 / 1,187.8** | **702.9 / 1,028.8** | 1,115.5 / 1,708.0 | 1,449.0 / 7,914.4 | **1.98× / 6.66×** |
| **T4** | Post-notify small talk | 22.4 | 53.0 | **540.1 / 803.6** | **461.7 / 540.6** | 602.0 / 740.6 | 895.4 / 5,793.8 | **1.66× / 7.21×** |
| **T5** | Follow-up question | 23.9 | 53.3 | **496.9 / 633.3** | **487.1 / 683.5** | 567.8 / 653.4 | 916.4 / 6,343.4 | **1.84× / 10.02×** |
| **T6** | Farewell (`end_session`, 2-step) | 23.3 | 54.1 | **495.6 / 538.8** | **512.5 / 521.6** | 709.7 / 712.0 | 1,156.1 / 3,203.1 | **2.33× / 5.94×** |
| **Median** | **All 6 turns** | **23.1** | **53.2** | **496.3 / 586.1** | **474.4 / 531.1** | **584.9 / 682.7** | **905.9 / 4,910.9** | **1.83× / 8.38×** |

*(Add `320 ms` `END_SILENCE_MS` + `40 ms` speaker preroll to `fa` for total perceived visitor-to-speaker turn latency: **~587–856 ms** on 1-step Kokoro `snake` turns vs. **~1,000–1,275 ms** on Qwen3-TTS.)*

---

## 3. Identified Bugs & Next Optimization Targets (Both Paths)

### ROCm Path
1. **MIOpen `NORMAL` find-mode trap (`53×` cold-shape stall):** Always set `MIOPEN_FIND_MODE=FAST` in ROCm audio/TTS services to prevent `IsEnoughWorkspace` (`GemmFwdRest`) stalls on dynamic sequence lengths.
2. **PyTorch ROCm `BComplex32` crash under BF16 autocast:** `torch.amp.autocast("cuda", dtype=torch.bfloat16)` crashes in `kokoro/istftnet.py:98` (`NotImplementedError: "mul_cuda" not implemented for 'BComplex32'`). Guarding `stft.inverse()` in FP32 would unlock BF16 across the rest of the backbone (projected `~80–90 ms` on `gfx1151`).
3. **Eager `Qwen3-TTS-0.6B` (`0.54× RT`):** Requires HIP graphs (`PredictorGraph` + `TalkerGraph`) + fixed-bucket vocoder padding to achieve `1.5× RT` (`642 ms` TTFA).

### HRX Loom Path (Priority Targets for Further Loom Optimization)
1. **`kokoro-tts-loom` median gap vs. tuned ROCm BF16 (`144.9 ms` / `33.0× RT` vs. `91.6 ms` / `53.1× RT` at `1.0×`, `138.1 ms` vs. `82.2 ms` at `1.2×`):** Profile HAL dispatches in `kokoro-tts-loom` and fuse iSTFTNet ResBlocks to close the ~1.6× kernel gap vs. ROCm BF16.
2. **`qwen3-tts-loom` steady-state RTF (`0.92` vs. HIP-graphed ROCm `0.67`):** Fuse Talker/Predictor decode steps and vocoder chunk dispatches to widen the real-time margin below `0.50 RTF`.
3. **2-step tool turn TTFT (`~580–630 ms` on T3 `notify_occupants`):** Trim tool-argument verbosity so Gemma emits `notify_occupants` in fewer tokens (~150–200 ms savings on every notification turn).
4. **Sub-sentence / streaming vocoder chunks in `kokoro-tts-loom`:** Streaming PCM blocks instead of whole sentences would pull TTFA from `~122 ms` toward `<60 ms`.
