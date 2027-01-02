# End-to-End Doorbell Voice-Concierge Benchmark: AMD HRX Loom vs. 1:1 Equalized ROCm Across Hardware Power Modes

<!-- benchmark-meta
benchmark_id: e2e-loom-vs-legacy-power-modes
status: historical-study
generated_at: 2026-12-29
hardware: AMD Strix Halo (gfx1151, 124 GiB unified RAM)
runtime_invariant: legacy split loom-serve vs ROCm baseline
raw_json: e2e-loom-vs-legacy-power-modes.json
harness: scripts/run_e2e_doorbell_bench.py
-->

**Platform:** AMD Ryzen AI Max+ 395 w/ Radeon 8060S Graphics (`gfx1151`, 124 GiB unified memory, ROCm `10.1.0-3`)  
**Benchmark Runner:** [`scripts/run_e2e_doorbell_bench.py`](../../scripts/run_e2e_doorbell_bench.py)  
**Machine-Readable Summary:** [`docs/benchmarks/e2e-loom-vs-legacy-power-modes.json`](e2e-loom-vs-legacy-power-modes.json)

---

## Executive Summary

[`scripts/run_e2e_doorbell_bench.py`](../../scripts/run_e2e_doorbell_bench.py) exercises the **complete production doorbell session pipeline** end-to-end across all three hardware EC power modes (`quiet` 55 W, `balanced` 85 W, `performance` 120 W) with:
- **Zero static fallback phrases** (`0/16` static TTS hits on every cell — every turn runs real dynamic LLM generation + live streaming 24 kHz TTS).
- **100% native structured `tool_calls` on both backends** (`n=6` 1-step turns + `n=10` 2-step post-tool turns on Loom `db3e45e` via decoupled stateless vision describe + text-only `X-Loom-Session`, matching ROCm's `n=6–8` 1-step + `n=8–10` 2-step split).
- **Unique realistic `1024x576` porch camera frame per scenario** (preventing artificial cross-visitor image KV cache reuse).
- **Identical client-side `llm_decode_tps` measurement** on both backends, identical frozen 16 kHz visitor speech clips, native 10 ms C++17 `libwebrtc-audio-processing-1` AEC/NS (`120 ms` delay), Silero VAD v5 ONNX (`END_SILENCE_MS=470`), concurrent LLM-to-TTS streaming (`_tts_consumer`), and early 28-character first-clause splitting.

### Headline Results (Clean 6-Cell Run, Zero Static Phrases, Native Tool Calls on Both Sides)

| Power Mode (`EC 0x31`) | Backend Stack | Median E2E Excl. Silence (all 16 turns) | Median E2E Incl. `470 ms` Silence (Median / p95) | 1-Step Live Turns (`s1`) Excl. Silence | 2-Step Tool Turns (`s2`) Excl. Silence | Time-to-Notify Excl. Silence | Loom Speedup vs. ROCm (excl. / incl. `470 ms`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`quiet` (`0x02`, 55 W)** | **HRX Loom (`loom`)** | **1,561.9 ms** | **2,031.9** / **2,826.6 ms** | **985.5 ms** *(n=6)* | **1,643.4 ms** *(n=10)* | **774.8 ms** | **1.27x / 1.21x** |
| **`quiet` (`0x02`, 55 W)** | **1:1 ROCm (`rocm`)** | 1,979.0 ms | 2,449.0 / 3,248.4 ms | 1,065.8 ms *(n=8)* | 2,626.2 ms *(n=8)* | 1,258.4 ms | 1.00x |
| **`balanced` (`0x00`, 85 W)** | **HRX Loom (`loom`)** | **1,340.6 ms** | **1,810.6** / **2,880.0 ms** | 865.2 ms *(n=6)* | **1,657.9 ms** *(n=10)* | **869.1 ms** | **1.65x / 1.48x** |
| **`balanced` (`0x00`, 85 W)** | **1:1 ROCm (`rocm`)** | 2,207.6 ms | 2,677.6 / 2,895.3 ms | **784.4 ms** *(n=6)* | 2,283.0 ms *(n=10)* | 987.7 ms | 1.00x |
| **`performance` (`0x01`, 120 W)** | **HRX Loom (`loom`)** | **1,323.8 ms** | **1,793.8** / 2,866.6 ms | **734.1 ms** *(n=6)* | **1,343.7 ms** *(n=10)* | **632.9 ms** | **1.53x / 1.39x** |
| **`performance` (`0x01`, 120 W)** | **1:1 ROCm (`rocm`)** | 2,027.1 ms | 2,497.1 / **2,763.7 ms** | 828.3 ms *(n=6)* | 2,088.5 ms *(n=10)* | 993.7 ms | 1.00x |

1. **HRX Loom sweeps overall E2E (`1.27x–1.65x` faster excl. silence), 2-step post-tool turns (`1.38x–1.60x` faster), and household notification speed (`1.14x–1.62x` faster) across all three power modes.**
2. **Decoupling stateless vision `SCENE:` describe from text-only `X-Loom-Session` (`db3e45e`)** restored 100% native Gemma-4 structured `tool_calls` on `loom-serve`, cutting Loom's Step-2 post-tool TTFT by **`4.4x–7.6x`** (`695–753 ms` → **`97.9–156.7 ms`**), 2-step E2E turns by **`779–1,388 ms`**, and p95 tail latency by **`965–1,524 ms`**.
3. **`55 W` quiet Loom (`1,561.9 ms` median, `1,643.4 ms` 2-step) beats `120 W` performance ROCm (`2,027.1 ms` median, `2,088.5 ms` 2-step) by `1.30x`.**

---

## Model-by-Model Breakdown

| Power Mode | Backend | Prefill `1024x576` (ms) | STT `Granite-470M` (ms) | VLM Step-2 Post-Tool TTFT (ms) | TTS 1st Chunk Med / p95 (ms) | TTS RTF | Time-to-Notify Excl. Silence (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`quiet` (55 W)** | **Loom** | 1,700.3 | 40.0 | **129.6** | **591.3** / **768.6** | 1.08 | **774.8** |
| **`quiet` (55 W)** | **ROCm** | **1,009.6** | **31.4** | 283.5 | 609.7 / 901.4 | **0.69** | 1,258.4 |
| **`balanced` (85 W)** | **Loom** | 1,432.6 | 29.7 | **156.7** | **574.6** / **738.3** | 1.05 | **869.1** |
| **`balanced` (85 W)** | **ROCm** | **842.5** | **21.2** | 189.9 | 641.9 / 913.2 | **0.67** | 987.7 |
| **`performance` (120 W)** | **Loom** | 1,171.0 | 29.9 | **97.9** | **545.1** / **733.3** | 0.86 | **632.9** |
| **`performance` (120 W)** | **ROCm** | **840.4** | **19.7** | 150.3 | 745.7 / 1,084.4 | **0.68** | 993.7 |

---

## Workload-by-Workload Breakdown (Median E2E Latency, Excl. `470 ms` Silence)

| Doorbell Workload / Turn Type | `quiet` Loom | `quiet` ROCm | `balanced` Loom | `balanced` ROCm | `perf` Loom | `perf` ROCm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Vague Greeting** (`s1`) | **1,052 ms** | 1,075 ms | **752 ms** | 753 ms | **691 ms** | 756 ms |
| **Standby Small Talk** (`0-STT`, `s1`) | 1,203 ms | **1,105 ms** | **865 ms** | 963 ms | **882 ms** | 1,343 ms |
| **Timeout Goodbye** (`0-STT`, `s1`) | **868 ms** | 1,030 ms | 1,066 ms | **774 ms** | **835 ms** | 1,323 ms |
| **Solicitor Goodbye** (`s2`) | 1,643 ms | **1,456 ms** | **1,107 ms** | 1,196 ms | **1,115 ms** | 1,132 ms |
| **FedEx Delivery + Notify** (`s2`) | **1,888 ms** | 2,780 ms | **1,332 ms** | 2,395 ms | **1,299 ms** | 2,269 ms |
| **Fast Amazon Drop + Notify** (`s2`) | **1,776 ms** | 2,695 ms | **2,083 ms** | 2,318 ms | **1,751 ms** | 2,213 ms |
| **Solar Solicitor + Notify** (`s2`) | **1,939 ms** | 2,547 ms | 2,413 ms | **2,061 ms** | **1,557 ms** | 2,015 ms |
| **Urgent Barge-In + Notify** | 1,749 ms (`s2`) | **1,055 ms** (`s1`) | **1,791 ms** (`s2`) | 2,357 ms (`s2`) | **1,898 ms** (`s2`) | 2,027 ms (`s2`) |

---

## True 1:1 Weights & Disclosed Architectural Differences

Both backends run **identical model checkpoints**:
- **STT:** `ibm-granite/granite-speech-5.0-470m-turboctc` (`b8e0718e`, BF16)
- **VLM + Vision:** `unsloth/gemma-4-E4B-it-GGUF` (`gemma-4-E4B-it-Q4_K_M.gguf` + `mmproj-F16.gguf`, `bfc15c38`) + `AtomicChat/gemma-4-E4B-it-assistant-GGUF` (`Q8_0`, `d87ced30`)
- **TTS:** `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (`85e237c1`, voice `aiden`, 24 kHz PCM16, 8-frame Block 1)

Genuine runtime/architectural differences (kept as-is rather than artificially handicapped):
1. **Speculative drafting:** Loom natively runs `gemma4-assistant` (`draft_depth=3`); `llama-server` loaded `-md` without error but drafted `0` tokens (`llamacpp:spec_decode_num_draft_tokens_total = 0`).
2. **TTS vocoder precision & Block 2+ chunking:** ROCm runs `speech_tokenizer` in `BF16` with 8-frame blocks and 25-frame left context padded to `(8, 16, 24, 33)`; `qwen3-tts-loom` runs the vocoder in `F32` with 16-frame Block 2+ and 10-frame compact context. (Further `qwen3-tts-loom` kernel optimizations are tracked separately.)
3. **Vision prefill topology:** Loom decouples stateless vision `SCENE:` describe from text-only `X-Loom-Session` (so Gemma-4 emits 100% native `tool_calls` on warm KV); ROCm passes `image_url` directly into `llama-server --jinja` slot 0.
4. **Granite STT runtime:** Loom runs AOT-compiled GPU kernels; `home-voice-rocm-speech` runs eager PyTorch ROCm BF16.
