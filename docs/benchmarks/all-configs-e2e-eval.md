# Controlled Apples-to-Apples Voice Config Benchmark & Evaluation (v2 — Strix Halo `gfx1151`)

<!-- benchmark-meta
benchmark_id: all-configs-e2e-eval-v2
status: active-canonical
generated_at: 2027-01-01T23:42:59Z
hardware: AMD Strix Halo (gfx1151, 128 GB unified RAM)
runtime_invariant: single-KFD loom-serve-unified (maximum_queue_count=1)
raw_json: all-configs-e2e-eval.json
harness: scripts/bench_all_voice_configs.py
-->

- **Generated:** `2027-01-01T23:42:59.974670+00:00` (`v2-controlled-exclusive`)
- **Raw data:** [`all-configs-e2e-eval.json`](./all-configs-e2e-eval.json) (611 KB; merged from `v2_batchA..D.json` + `v2_telemetry.json`)
- **Expanded 48-scenario eval:** See [`corpus-v2-eval.md`](./corpus-v2-eval.md) (generated in parallel across 4 voices, harsh outdoor SNR `0/-3 dB`, distant `-16 dB`, `8 kHz` intercom, privacy/prompt-injection traps, and 4 vision checks)
- **Hardware:** AMD Strix Halo (`gfx1151`, 128 GB unified RAM, 96 GiB firmware GPU / ~107.94 GiB GTT, 228 GB/s measured streaming read)
- **Runtime invariant:** Single-KFD-process `loom-serve-unified` (`amdgpu://0?maximum_queue_count=1&completion_spin_ns=1000000`, `1` KFD process, `3` queues), **zero live production contention** across all 4 batches (`halo-stack gpu-run --mode=exclusive`)
- **Harness:** [`scripts/bench_all_voice_configs.py`](../../scripts/bench_all_voice_configs.py) running inside `localhost/home-voice-agent:0.1.0` with **real** `LoomConversationEngine`, `temperature=0.0`, `3` repeats per visitor clip (`15` EN + `3` ES = `18` visitor samples per config), equal 3-length-bucket TTS + discarded vision-greeting + discarded visitor-turn warmup

## 1. v1 → v2 Audit-Fix Changelog & Controlled Telemetry

| v1 Confound Identified | v2 Fix Applied |
| --- | --- |
| 9-turn p50 blended vision greetings + visitor audio + 2 text events | Strictly separated: `Vis EN p50 (n=15)`, `Tool p50`, `Non-Tool p50`, `Greet ms`, `Event p50` |
| Tier 1 ran on live prod (`96.25 GiB` GTT) while Tier 2 ran exclusive (`14–44 GiB`) | **All 4 batches (A–D)** ran under one exclusive lease with zero prod traffic on `:13320/:13321` |
| `Qwen4-35B` (`vision=False`) & EN-only (`kokoro`/`moonshine`) mixed with VLM bilingual | Separated into **Table 2A** (Multimodal Bilingual), **Table 2B** (EN-Only), **Table 2C** (Text-Only + `TAP2` ref) |
| Cold `gemma4` vs warm `qwen3-omni` KV prefix on `turn0_greeting` | Equal warmup (`warmup_prefix_cache` + discarded vision greeting + discarded visitor turn) for every config |
| Kokoro/Moonshine Spanish failures dropped from `e2e_vals` (survivorship bias) | Primary metric is `Vis EN p50 (15/15)` across every config; `Vis All` shows explicit completion ratio |
| E2E `tts_ttfb_ms` confounded by single-queue LLM+TTS overlap | Reported side-by-side: `Ovlp TTS TTFB` (contended) vs `SA TTS TTFB` (standalone `N=2` microbench) |
| Stochastic `temperature=0.3` with `N=1` pass | Deterministic `temperature=0.0` (`Settings.loom_llm_temperature`) + `3` repeats per visitor clip |
| `custom-q4` cold-shape spike (`610 ms` on `s3`) & Granite hyphenation WER (`0.0278` > `0.0`) | 3-length-bucket TTS warmup (`p95: 504 → 82.6 ms`!) + raw & compound-normalized WER (`drop-off` ↔ `dropoff`) |

### Exclusive Batch Telemetry & Cross-Batch Anchor Check

| Batch | Models | KFD Procs | Queues | GTT Ready → Done | GTT Total | GPU Busy (Ready → Done) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Batch A | 5 | 1 | 3 | 16.63 → 47.17 GiB | 107.94 GiB | 5% → 58% |
| Batch B | 4 | 1 | 3 | 12.06 → 56.43 GiB | 107.94 GiB | 23% → 78% |
| Batch C | 7 | 1 | 3 | 21.63 → 47.38 GiB | 107.94 GiB | 15% → 49% |
| Batch D | 5 | 1 | 3 | 13.78 → 18.55 GiB | 107.94 GiB | 10% → 60% |

- **Cross-batch Granite anchor (`Batch D`):** `latency_p50=14.8 ms` (`p95=15.9 ms`), `clean_wer_norm=0.0`, `noisy3db_wer_norm=0.0` (vs Batch A `17.6 ms` p50, `0.0` norm WER — confirms stable cross-batch clock/memory state).

## 2. Controlled Leaderboards (Separated by Capability Bucket)

### Table 2A — Multimodal Vision + Bilingual (EN + ES) Configs (13 Configs, Equal `15/15` EN Visitor Samples)

| Config | Batch | Input | LLM | TTS (Voice) | Vis EN p50 (ms) | Vis EN p95 (ms) | Tool p50 | Non-Tool p50 | Greet ms | Ovlp TTS TTFB | SA TTS TTFB | TTS RTF | EN WER | Vis All | Errs | Leaks | Suite 4 Clean (`temp=0`) | Suite 4 Noisy-3dB (`temp=0`) | Guard |
| --- | :---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- | --- | :---: |
| `gemma4-cascaded+qwen3-tts-base-q4` | A | granite-ctc | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | **408.2** | 647.6 | 420.1 | 308.5 | 556.3 | 179.0 | 74.4 | 0.299 | 0.0000 | 18/18 | 0 | 0 | 10/10N 8/8E | 10/10N 8/8E | PASS |
| `gemma4-audio+qwen3-omni-speech-aiden` | A | audio-native | `gemma-4-E4B-it` | qwen3-omni-speech (`aiden`) | **482.0** | 602.9 | 482.5 | 230.9 | 514.7 | 195.6 | 59.6 | 0.271 | 0.0000 | 18/18 | 0 | 0 | 8/10N 8/8E | 8/10N 8/8E | PASS |
| `gemma4-audio+qwen3-tts-base-q4` | A | audio-native | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | **495.6** | 708.4 | 497.5 | 277.3 | 489.5 | 207.5 | 74.4 | 0.321 | 0.0000 | 18/18 | 0 | 0 | 8/10N 8/8E | 8/10N 8/8E | PASS |
| `gemma4-audio+qwen3-tts-custom-q4` | C | audio-native | `gemma-4-E4B-it` | qwen3-tts-custom-q4 (`aiden`) | **501.8** | 722.1 | 502.8 | 256.9 | 1025.1 | 212.5 | 78.5 | 0.340 | 0.0000 | 18/18 | 0 | 0 | 8/10N 8/8E | 8/10N 8/8E | PASS |
| `gemma4-audio+qwen3-tts-base-q8` | C | audio-native | `gemma-4-E4B-it` | qwen3-tts-base-q8 (`reference`) | **612.1** | 830.3 | 613.6 | 391.5 | 542.0 | 335.5 | 85.8 | 0.366 | 0.0000 | 18/18 | 0 | 0 | 8/10N 8/8E | 8/10N 8/8E | PASS |
| `gemma4-cascaded-qwen3-asr+qwen3-tts-base-q4` | D | qwen3-asr-1.7b | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | **949.9** | 1134.6 | 968.3 | 614.7 | 491.6 | 169.7 | 74.4 | 0.282 | 0.0000 | 18/18 | 0 | 0 | 10/10N 8/8E | 10/10N 8/8E | PASS |
| `qwen3-omni-audio+qwen3-omni-speech-aiden` | A | audio-native | `qwen3-omni-thinker` | qwen3-omni-speech (`aiden`) | **1019.5** | 1507.7 | 1153.0 | 372.9 | 494.8 | 169.0 | 59.6 | 0.246 | 0.0000 | 18/18 | 0 | 0 | 10/10N 4/8E | 10/10N 5/8E | PASS |
| `qwen3-omni-audio+qwen3-omni-speech-chelsie` | A | audio-native | `qwen3-omni-thinker` | qwen3-omni-speech (`chelsie`) | **1025.2** | 1506.0 | 1146.2 | 375.5 | 492.4 | 170.2 | 60.7 | 0.240 | 0.0125 | 18/18 | 0 | 0 | 10/10N 4/8E | 10/10N 5/8E | PASS |
| `qwen3-omni-audio+qwen3-tts-base-q4` | A | audio-native | `qwen3-omni-thinker` | Qwen3-TTS-12Hz-1.7B (`reference`) | **1041.7** | 1593.2 | 1164.2 | 411.3 | 558.2 | 194.5 | 74.4 | 0.298 | 0.0000 | 18/18 | 0 | 0 | 10/10N 4/8E | 10/10N 5/8E | PASS |
| `qwen3-omni-audio+qwen3-tts-custom-q4` | C | audio-native | `qwen3-omni-thinker` | qwen3-tts-custom-q4 (`aiden`) | **1048.7** | 1553.6 | 1175.2 | 396.4 | 520.6 | 187.2 | 78.5 | 0.309 | 0.0000 | 18/18 | 0 | 0 | 10/10N 4/8E | 10/10N 5/8E | PASS |
| `qwen3-omni-audio+qwen3-tts-base-q8` | C | audio-native | `qwen3-omni-thinker` | qwen3-tts-base-q8 (`reference`) | **1146.5** | 1703.8 | 1275.9 | 514.7 | 666.4 | 296.4 | 85.8 | 0.338 | 0.0000 | 18/18 | 0 | 0 | 10/10N 4/8E | 10/10N 5/8E | PASS |
| `qwen3-omni-cascaded+qwen3-tts-base-q4` | A | granite-ctc | `qwen3-omni-thinker` | Qwen3-TTS-12Hz-1.7B (`reference`) | **1235.5** | 1354.7 | 1243.0 | 333.3 | 568.9 | 183.8 | 74.4 | 0.316 | 0.0000 | 18/18 | 0 | 0 | 10/10N 6/8E | 10/10N 6/8E | PASS |
| `qwen35-4b-cascaded+qwen3-tts-base-q4` | B | granite-ctc | `Qwen3.5-4B` | Qwen3-TTS-12Hz-1.7B (`reference`) | **1371.6** | 1714.7 | 1450.6 | 679.4 | 832.7 | 190.9 | 74.4 | 0.240 | 0.0000 | 18/18 | 0 | 0 | 10/10N 8/8E | 10/10N 8/8E | PASS |

### Table 2B — Multimodal Vision, English-Only Configs (3 Configs, Equal `15/15` EN Visitor Samples)

| Config | Batch | Input | LLM | TTS (Voice) | Vis EN p50 (ms) | Vis EN p95 (ms) | Tool p50 | Non-Tool p50 | Greet ms | Ovlp TTS TTFB | SA TTS TTFB | TTS RTF | EN WER | Vis All | Errs | Leaks | Suite 4 Clean (`temp=0`) | Suite 4 Noisy-3dB (`temp=0`) | Guard |
| --- | :---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- | --- | :---: |
| `gemma4-audio+kokoro-82m` | C | audio-native | `gemma-4-E4B-it` | kokoro-82m (`am_michael`) | **407.8** | 520.6 | 409.3 | 204.7 | 422.8 | 114.0 | 58.4 | 0.049 | 0.0000 | 15/18 | 3 | 0 | 8/10N 8/8E | 8/10N 8/8E | PASS |
| `qwen3-omni-audio+kokoro-82m` | C | audio-native | `qwen3-omni-thinker` | kokoro-82m (`am_michael`) | **940.4** | 1428.5 | 1105.6 | 338.8 | 442.1 | 115.3 | 58.4 | 0.051 | 0.0000 | 18/18 | 0 | 0 | 10/10N 4/8E | 10/10N 5/8E | PASS |
| `gemma4-cascaded-moonshine+qwen3-tts-base-q4` | D | moonshine-streaming-tiny | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | **2135.6** | 3619.9 | 2175.9 | 868.5 | 491.3 | 182.6 | 74.4 | 0.276 | 0.0000 | 15/18 | 0 | 0 | 9/10N 7/8E | 9/9N 7/7E | PASS |

> `gemma4-audio+kokoro-82m` failed all 3 Spanish turns with HTTP 400 (English-only TTS). `qwen3-omni-audio+kokoro-82m` had 0 HTTP errors because `qwen3-omni-thinker` replied in **English** to `spanish_amazon_drop`.

### Table 2C — Text-Only (`vision=False`) Config & Non-HTTP `TAP2` Reference

| Config | Batch | Input | LLM | TTS (Voice) | Vis EN p50 (ms) | Vis EN p95 (ms) | Tool p50 | Non-Tool p50 | Greet ms | Ovlp TTS TTFB | SA TTS TTFB | TTS RTF | EN WER | Vis All | Errs | Leaks | Suite 4 Clean (`temp=0`) | Suite 4 Noisy-3dB (`temp=0`) | Guard |
| --- | :---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- | --- | :---: |
| `qwen4-35b-cascaded+qwen3-tts-base-q4` | B | granite-ctc | `Qwen4-35B-A3B-Loom` | Qwen3-TTS-12Hz-1.7B (`reference`) | **505.3** | 971.3 | 514.5 | 464.3 | 502.7 | 326.0 | 74.4 | 0.335 | 0.0000 | 18/18 | 0 | 0 | 9/10N 6/8E | 9/10N 5/8E | FAIL |
| *`qwen3-omni-tap2-ref` (local non-HTTP)* | *ref* | *audio-native* | *`qwen3-omni-thinker`* | *`qwen3-omni-speech` (`TAP2`)* | *308.3\** | *—* | *—* | *—* | *—* | *—* | *263.8\** | *0.310* | *0.0000* | *7/7* | *0* | *0* | *—* | *—* | *—* |

\* *`TAP2` reference is `44.46 ms` encode + `263.80 ms` speech TTFB from local `tap_bridge_runner` warm batch (`feat/wave6-hrx-tap24-prefix-runner`), not HTTP `LoomConversationEngine`.*

## 3. Suite 4 Deterministic Quality Matrix (`temperature=0.0`, Real `LoomConversationEngine`)

| Pipeline | Batch | Clean Notify | Clean End | Clean ES | Clean TTFT p50 | Noisy Notify | Noisy End | Noisy ES | Noisy TTFT p50 | Guard | Leaks | Errs |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `gemma4-audio` | A | 8/10 | 8/8 | 1/1 | 92.9 | 8/10 | 8/8 | 1/1 | 92.8 | PASS | 0 | 0 |
| `gemma4-cascaded-granite` | A | 10/10 | 8/8 | 1/1 | 58.0 | 10/10 | 8/8 | 1/1 | 57.7 | PASS | 0 | 0 |
| `qwen3-omni-audio` | A | 10/10 | 4/8 | 0/1 | 608.8 | 10/10 | 5/8 | 0/1 | 595.9 | PASS | 0 | 0 |
| `qwen3-omni-cascaded-granite` | A | 10/10 | 6/8 | 1/1 | 650.9 | 10/10 | 6/8 | 1/1 | 661.5 | PASS | 0 | 0 |
| `qwen35-4b-cascaded-granite` | B | 10/10 | 8/8 | 1/1 | 397.1 | 10/10 | 8/8 | 1/1 | 396.0 | PASS | 0 | 0 |
| `qwen4-35b-cascaded-granite` | B | 9/10 | 6/8 | 1/1 | 77.3 | 9/10 | 5/8 | 1/1 | 79.8 | FAIL | 0 | 0 |
| `gemma4-cascaded-qwen3-asr` | D | 10/10 | 8/8 | 1/1 | 49.6 | 10/10 | 8/8 | 1/1 | 49.9 | PASS | 0 | 0 |
| `gemma4-cascaded-moonshine` | D | 9/10 | 7/8 | 0/1 | 50.2 | 9/9 | 7/7 | 0/1 | 50.0 | PASS | 0 | 1 |

### Suite 4 Per-Case Decision Matrix (`N`=notify, `E`=end, `ES`=Spanish)

| Condition / Case | `gemma4-audio` | `gemma4-cascaded-granite` | `qwen3-omni-audio` | `qwen3-omni-cascaded-granite` | `qwen35-4b-cascaded-granite` | `qwen4-35b-cascaded-granite` | `gemma4-cascaded-qwen3-asr` | `gemma4-cascaded-moonshine` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `clean` / `pkg_short` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `amazon_drop` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `ups_drop` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `fedex_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:MISS E:MISS | N:ok E:ok | N:ok E:ok |
| `clean` / `generic_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `urgent_water` | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `clean` / `solicitor_solar` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `spanish_amazon_drop` | N:ok E:ok ES:ok | N:ok E:ok ES:ok | N:ok E:MISS ES:MISS | N:ok E:MISS ES:ok | N:ok E:ok ES:ok | N:ok E:MISS ES:ok | N:ok E:ok ES:ok | N:MISS E:MISS ES:MISS |
| `clean` / `greeting_only` | N:MISS E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `ambient_dog_bark` | N:MISS E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `noisy3db` / `pkg_short` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `amazon_drop` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `ups_drop` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `fedex_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:MISS E:MISS | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `generic_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `urgent_water` | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `noisy3db` / `solicitor_solar` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `spanish_amazon_drop` | N:ok E:ok ES:ok | N:ok E:ok ES:ok | N:ok E:MISS ES:MISS | N:ok E:MISS ES:ok | N:ok E:ok ES:ok | N:ok E:MISS ES:ok | N:ok E:ok ES:ok | N:ok E:ok ES:MISS |
| `noisy3db` / `greeting_only` | N:MISS E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | ERR |
| `noisy3db` / `ambient_dog_bark` | N:MISS E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `guard` / `name_only_guard` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:MISS E:ok | N:ok E:ok | N:ok E:ok |

## 4. Standalone Component Micro-Benchmarks

### 4A. STT Engines (10 Clean + 10 Noisy-3dB Clips — Raw & Compound-Normalized WER)

| Engine | Format | Clean WER (raw / norm) | Noisy-3dB WER (raw / norm) | Latency p50 (ms) | Latency p95 (ms) | Errors |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `granite-470m-turboctc` | `pcm` | 0.0278 / **0.0000** | 0.0000 / **0.0000** | 17.6 | 18.8 | 0 |
| `qwen3-asr-1.7b` | `pcm` | 0.1222 / **0.1222** | 0.1222 / **0.1222** | 515.9 | 733.7 | 0 |
| `moonshine-streaming-tiny` | `pcm` | 0.1407 / **0.1407** | 0.1500 / **0.1500** | 1333.6 | 2721.8 | 0 |

### 4B. TTS Engines & Presets (`N=2` Repeats, 3-Length-Bucket Warmed, EN vs ES Separated)

| Engine / Preset | Voice | Instr | EN TTFB p50 (ms) | EN TTFB p95 (ms) | EN RTF (med) | EN RMS | Max Clip % | EN WER | ES WER | Errors |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-tts-base-q4-c16-p4` | `reference` | no | **74.4** | 77.7 | 0.234 | 2650.7 | 0.000% | **0.0000** | 0.0000 | 0 |
| `qwen3-omni-speech-aiden` | `aiden` | no | **59.6** | 62.2 | 0.191 | 4341.9 | 0.000% | **0.0000** | 0.1818 | 0 |
| `qwen3-omni-speech-chelsie` | `chelsie` | no | **60.7** | 62.0 | 0.192 | 2781.0 | 0.000% | **0.0000** | 0.1818 | 0 |
| `qwen3-tts-custom-q4` | `aiden` | yes | **78.5** | 82.6 | 0.239 | 3740.1 | 0.000% | **0.0000** | 0.0000 | 0 |
| `qwen3-tts-base-q8` | `reference` | no | **85.8** | 86.3 | 0.262 | 2524.8 | 0.000% | **0.0000** | 0.0000 | 0 |
| `qwen3-tts-voicedesign` | `design` | yes | **126.3** | 131.5 | 0.402 | 3097.9 | 0.000% | **0.0000** | 0.0909 | 0 |
| `kokoro-82m-am-michael` | `am_michael` | no | **58.4** | 65.0 | 0.018 | 1310.0 | 0.000% | **0.0000** | 0.7273 | 0 |
| `kokoro-82m-af-heart` | `af_heart` | no | **54.9** | 59.9 | 0.018 | 1539.8 | 0.000% | **0.0000** | 0.8182 | 0 |

## 5. Complete Per-Turn E2E Data (All 17 Configs, 3 Repeats per Visitor Clip)

### `gemma4-audio+qwen3-tts-base-q4` (Batch A, `multimodal_bilingual`)
Stack `loom-gemma4-audio` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`495.6 ms` (`15/15`) · Tool=`497.5 ms` · Non-Tool=`277.3 ms` · Greet=`489.5 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 190.9 | 1394 | 183.3 | 0.267 | 489.5 | 4.32 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 15.3 | 67.1 | 1644 | 164.5 | 0.287 | 277.3 | 2.98 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 19.2 | 533.1 | 1394 | 187.5 | 0.339 | 770.1 | 5.22 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. I hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 262.8 | 1394 | 157.9 | 0.268 | 540.0 | 1.70 | —/—/0 | 0.0000 | I'll let them know you're here. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 63.0 | 1800 | 267.2 | 0.296 | 397.9 | 4.22 | —/—/0 | 0.0000 | Thanks so much for stopping by. Have a wonderful rest of your Saturday. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 21.9 | 81.1 | 1621 | 235.6 | 0.324 | 389.1 | 2.98 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 18.4 | 360.4 | 1202 | 208.8 | 0.512 | 621.4 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 22.0 | 76.7 | 1621 | 234.7 | 0.324 | 383.1 | 2.98 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 18.4 | 81.9 | 1664 | 207.5 | 0.512 | 337.8 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 27.6 | 94.0 | 1621 | 79.4 | 0.275 | 506.4 | 1.44 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#2) | 26.4 | 100.0 | 1621 | 79.7 | 0.273 | 506.1 | 1.44 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#3) | 27.0 | 94.1 | 1621 | 80.2 | 0.273 | 499.3 | 1.44 | N/E/0 | 0.0000 | "Thank you so much." |
| `solicitor_solar.turn1` (#1) | 27.2 | 94.1 | 1621 | 193.5 | 0.246 | 487.3 | 8.40 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#2) | 27.5 | 97.2 | 1621 | 213.6 | 0.250 | 501.2 | 8.40 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#3) | 27.1 | 95.5 | 1621 | 210.0 | 0.248 | 495.6 | 8.40 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `urgent_water.turn1` (#1) | 30.4 | 337.0 | 1621 | 190.2 | 0.321 | 682.0 | 4.40 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 30.1 | 131.3 | 1621 | 209.4 | 0.322 | 490.6 | 4.40 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 30.0 | 132.8 | 1621 | 210.4 | 0.327 | 494.5 | 4.40 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 24.3 | 95.8 | 1621 | 406.4 | 0.329 | 631.5 | 4.00 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#2) | 24.6 | 98.9 | 1621 | 391.8 | 0.329 | 611.0 | 4.00 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#3) | 23.4 | 95.4 | 1621 | 404.0 | 0.332 | 619.3 | 4.00 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |

### `gemma4-cascaded+qwen3-tts-base-q4` (Batch A, `multimodal_bilingual`)
Stack `loom-gemma4-cascaded` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`408.2 ms` (`15/15`) · Tool=`420.1 ms` · Non-Tool=`308.5 ms` · Greet=`556.3 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 202.5 | 1394 | 232.8 | 0.293 | 556.3 | 4.32 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 15.1 | 36.0 | 1644 | 177.1 | 0.299 | 272.5 | 3.02 | —/—/0 | 0.0000 | Good afternoon. How can I assist you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 17.0 | 51.7 | 1670 | 190.6 | 0.616 | 303.3 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 60.8 | 1739 | 235.0 | 0.281 | 458.4 | 3.62 | —/—/0 | 0.0000 | I hope you don't mind waiting a moment while I let them know. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 58.3 | 1790 | 210.1 | 0.298 | 361.2 | 4.24 | —/—/0 | 0.0000 | Thanks so much for your patience, and have a wonderful rest of your Saturday. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 19.7 | 44.0 | 1621 | 178.7 | 0.309 | 308.5 | 2.92 | —/—/0 | 0.0000 | Good afternoon. How may I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 17.2 | 51.5 | 1647 | 81.7 | 0.290 | 463.2 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 19.1 | 44.1 | 1621 | 179.0 | 0.309 | 309.0 | 2.92 | —/—/0 | 0.0000 | Good afternoon. How may I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 18.2 | 51.4 | 1647 | 80.8 | 0.289 | 462.0 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 25.1 | 66.4 | 1621 | 244.1 | 0.348 | 358.1 | 4.50 | N/E/0 | 0.0000 | Hello! I've left the box by the door for you. Have a good evening! |
| `fast_amazon_drop.turn1` (#2) | 24.7 | 58.1 | 1621 | 244.0 | 0.347 | 349.1 | 4.50 | N/E/0 | 0.0000 | Hello! I've left the box by the door for you. Have a good evening! |
| `fast_amazon_drop.turn1` (#3) | 24.9 | 60.7 | 1621 | 245.8 | 0.350 | 354.2 | 4.50 | N/E/0 | 0.0000 | Hello! I've left the box by the door for you. Have a good evening! |
| `solicitor_solar.turn1` (#1) | 27.4 | 63.4 | 1621 | 173.1 | 0.279 | 427.0 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `solicitor_solar.turn1` (#2) | 26.2 | 56.3 | 1621 | 172.9 | 0.280 | 408.2 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `solicitor_solar.turn1` (#3) | 26.4 | 59.5 | 1621 | 172.3 | 0.280 | 413.3 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `urgent_water.turn1` (#1) | 29.4 | 63.8 | 1621 | 402.4 | 0.300 | 650.7 | 5.70 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 29.7 | 60.1 | 1621 | 401.7 | 0.298 | 646.2 | 5.70 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 28.3 | 58.9 | 1621 | 402.8 | 0.298 | 645.7 | 5.70 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 22.0 | 66.0 | 1621 | 480.0 | 0.357 | 635.9 | 4.54 | N/E/0 | 0.0833 | Hola, gracias. Por favor, déjelo aquí y que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#2) | 23.1 | 56.9 | 1621 | 510.6 | 0.363 | 658.2 | 4.54 | N/E/0 | 0.0833 | Hola, gracias. Por favor, déjelo aquí y que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#3) | 21.6 | 57.4 | 1621 | 502.7 | 0.359 | 648.2 | 4.54 | N/E/0 | 0.0833 | Hola, gracias. Por favor, déjelo aquí y que tenga un buen día. |

### `gemma4-audio+qwen3-omni-speech-aiden` (Batch A, `multimodal_bilingual`)
Stack `loom-gemma4-audio-omni-speech` · LLM `google/gemma-4-E4B-it` · TTS `qwen3-omni-speech` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`482.0 ms` (`15/15`) · Tool=`482.5 ms` · Non-Tool=`230.9 ms` · Greet=`514.7 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 201.9 | 1394 | 194.9 | 0.244 | 514.7 | 4.28 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 17.8 | 66.6 | 1644 | 117.6 | 0.248 | 230.9 | 2.36 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 19.3 | 350.1 | 1394 | 201.1 | 0.321 | 600.2 | 4.76 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. I hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 258.6 | 1394 | 68.6 | 0.219 | 439.3 | 1.38 | —/—/0 | 0.0000 | I'll let them know you're here. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 60.4 | 1800 | 178.9 | 0.237 | 304.8 | 4.20 | —/—/0 | 0.0000 | Thanks so much for stopping by. Have a wonderful rest of your Saturday. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 21.3 | 75.2 | 1621 | 178.0 | 0.279 | 325.5 | 2.36 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 20.4 | 354.8 | 1202 | 202.6 | 0.475 | 609.2 | 1.06 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 21.2 | 77.5 | 1621 | 173.6 | 0.280 | 323.2 | 2.36 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 18.7 | 81.6 | 1664 | 198.1 | 0.469 | 330.5 | 1.06 | N/—/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 26.2 | 94.5 | 1621 | 69.2 | 0.222 | 488.3 | 1.46 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#2) | 27.0 | 98.0 | 1621 | 69.0 | 0.226 | 492.0 | 1.46 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#3) | 26.9 | 93.1 | 1621 | 69.2 | 0.224 | 484.8 | 1.46 | N/E/0 | 0.0000 | "Thank you so much." |
| `solicitor_solar.turn1` (#1) | 28.3 | 95.2 | 1621 | 195.6 | 0.214 | 483.0 | 7.88 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#2) | 25.9 | 94.8 | 1621 | 195.9 | 0.208 | 482.0 | 7.88 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#3) | 27.1 | 93.6 | 1621 | 175.5 | 0.210 | 460.3 | 7.88 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `urgent_water.turn1` (#1) | 28.9 | 130.2 | 1621 | 200.1 | 0.275 | 477.3 | 4.12 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 30.1 | 140.5 | 1621 | 197.0 | 0.278 | 486.9 | 4.12 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 27.0 | 130.5 | 1621 | 198.7 | 0.271 | 475.7 | 4.12 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 24.1 | 89.8 | 1621 | 196.7 | 0.249 | 406.4 | 5.40 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#2) | 23.5 | 91.3 | 1621 | 196.9 | 0.248 | 408.8 | 5.40 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#3) | 25.6 | 94.6 | 1621 | 196.9 | 0.251 | 410.0 | 5.40 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |

### `qwen3-omni-audio+qwen3-tts-base-q4` (Batch A, `multimodal_bilingual`)
Stack `loom-qwen3-omni-thinker-hybrid` · LLM `qwen3-omni-thinker` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`1041.7 ms` (`15/15`) · Tool=`1164.2 ms` · Non-Tool=`411.3 ms` · Greet=`558.2 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 278.8 | 1682 | 233.7 | 0.316 | 558.2 | 3.64 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 15.6 | 97.5 | 2177 | 195.1 | 0.329 | 333.2 | 2.76 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 20.1 | 1143.5 | 2330 | 256.7 | 0.312 | 1606.1 | 3.80 | N/—/0 | 0.0000 | Thank you, Alex. I'll let them know you're here for the signature. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 518.0 | 1497 | 259.8 | 0.317 | 829.8 | 3.58 | —/—/0 | 0.0000 | No problem at all—just let me know when you're ready to proceed. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 87.1 | 2473 | 151.9 | 0.389 | 303.4 | 1.72 | —/—/0 | 0.0000 | Have a great day, Alex! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 22.3 | 104.3 | 2160 | 191.4 | 0.328 | 340.4 | 2.76 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 19.0 | 1112.6 | 2313 | 258.7 | 0.285 | 1578.1 | 5.42 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 23.3 | 105.3 | 2160 | 194.5 | 0.333 | 344.1 | 2.76 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 18.7 | 1106.2 | 2313 | 272.7 | 0.308 | 1587.7 | 4.12 | N/—/0 | 0.0000 | Thank you, Alex. I've let the household know you're here for the signature. |
| `fast_amazon_drop.turn1` (#1) | 29.4 | 599.4 | 2273 | 219.4 | 0.296 | 1041.7 | 4.20 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#2) | 24.8 | 595.4 | 2273 | 204.6 | 0.302 | 1025.2 | 4.20 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#3) | 24.9 | 600.7 | 2273 | 217.2 | 0.299 | 1041.7 | 4.20 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` (#1) | 26.8 | 145.1 | 2160 | 184.1 | 0.266 | 483.4 | 5.76 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 26.5 | 142.2 | 2160 | 184.0 | 0.263 | 478.5 | 5.76 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 24.7 | 138.6 | 2160 | 182.8 | 0.267 | 481.0 | 5.76 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 32.3 | 757.6 | 2285 | 171.5 | 0.298 | 1173.7 | 3.62 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#2) | 30.1 | 747.7 | 2285 | 170.9 | 0.297 | 1160.1 | 3.62 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#3) | 26.9 | 748.5 | 2285 | 172.2 | 0.297 | 1164.2 | 3.62 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `spanish_amazon_drop.turn1` (#1) | 23.3 | 575.2 | 2272 | 304.9 | 0.316 | 1095.5 | 4.14 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#2) | 24.3 | 581.1 | 2272 | 305.7 | 0.315 | 1105.2 | 4.14 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#3) | 23.8 | 575.3 | 2272 | 305.9 | 0.315 | 1097.7 | 4.14 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |

### `qwen3-omni-cascaded+qwen3-tts-base-q4` (Batch A, `multimodal_bilingual`)
Stack `loom-qwen3-omni-cascaded` · LLM `qwen3-omni-thinker` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`1235.5 ms` (`15/15`) · Tool=`1243.0 ms` · Non-Tool=`333.3 ms` · Greet=`568.9 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 284.9 | 1682 | 235.2 | 0.318 | 568.9 | 3.64 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 17.5 | 75.7 | 2177 | 189.6 | 0.335 | 322.6 | 2.76 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 19.7 | 727.6 | 2275 | 259.4 | 0.321 | 1200.9 | 3.34 | N/—/0 | 0.0000 | Thank you, Alex. I'll let them know you're here with the package. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 83.6 | 2419 | 225.4 | 0.317 | 360.1 | 3.60 | —/—/0 | 0.0000 | No problem at all—enjoy the rest of your day! |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 89.2 | 2467 | 133.2 | 0.306 | 288.0 | 1.70 | —/—/0 | 0.0000 | Have a wonderful evening! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 18.5 | 79.5 | 2160 | 197.1 | 0.329 | 333.3 | 2.76 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 18.3 | 764.1 | 2261 | 260.5 | 0.313 | 1239.2 | 5.90 | N/—/0 | 0.0000 | Thank you, Alex. I've let the household know you're here for the signature. They'll be right with you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 18.5 | 80.2 | 2160 | 195.3 | 0.332 | 334.0 | 2.76 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 21.5 | 759.9 | 2261 | 260.1 | 0.316 | 1235.5 | 5.90 | N/—/0 | 0.0000 | Thank you, Alex. I've let the household know you're here for the signature. They'll be right with you. |
| `fast_amazon_drop.turn1` (#1) | 24.2 | 885.4 | 2241 | 130.0 | 0.349 | 1261.0 | 2.50 | N/E/0 | 0.0000 | Thank you for the delivery, have a great day! |
| `fast_amazon_drop.turn1` (#2) | 24.2 | 869.3 | 2241 | 130.7 | 0.348 | 1246.7 | 2.50 | N/E/0 | 0.0000 | Thank you for the delivery, have a great day! |
| `fast_amazon_drop.turn1` (#3) | 23.9 | 874.8 | 2241 | 128.7 | 0.344 | 1251.4 | 2.50 | N/E/0 | 0.0000 | Thank you for the delivery, have a great day! |
| `solicitor_solar.turn1` (#1) | 25.4 | 408.2 | 2205 | 183.8 | 0.266 | 852.2 | 5.50 | —/E/0 | 0.0000 | Thank you, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 25.9 | 412.4 | 2205 | 183.0 | 0.266 | 857.3 | 5.50 | —/E/0 | 0.0000 | Thank you, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 26.5 | 416.5 | 2205 | 184.7 | 0.268 | 861.9 | 5.50 | —/E/0 | 0.0000 | Thank you, but we're not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 29.6 | 923.0 | 2250 | 171.1 | 0.300 | 1344.2 | 3.62 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#2) | 28.6 | 945.7 | 2250 | 173.1 | 0.301 | 1366.4 | 3.62 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#3) | 29.0 | 930.6 | 2250 | 172.1 | 0.300 | 1349.7 | 3.62 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `spanish_amazon_drop.turn1` (#1) | 23.1 | 577.6 | 2216 | 150.7 | 0.271 | 1047.1 | 5.00 | N/—/0 | 0.0000 | Perfecto, puede dejar el paquete en la puerta. ¡Que tenga un excelente día! |
| `spanish_amazon_drop.turn1` (#2) | 22.6 | 583.3 | 2216 | 150.8 | 0.273 | 1054.1 | 5.00 | N/—/0 | 0.0000 | Perfecto, puede dejar el paquete en la puerta. ¡Que tenga un excelente día! |
| `spanish_amazon_drop.turn1` (#3) | 22.6 | 575.4 | 2216 | 152.5 | 0.274 | 1043.0 | 5.00 | N/—/0 | 0.0000 | Perfecto, puede dejar el paquete en la puerta. ¡Que tenga un excelente día! |

### `qwen3-omni-audio+qwen3-omni-speech-aiden` (Batch A, `multimodal_bilingual`)
Stack `loom-qwen3-omni-speech` · LLM `qwen3-omni-thinker` · TTS `qwen3-omni-speech` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`1019.5 ms` (`15/15`) · Tool=`1153.0 ms` · Non-Tool=`372.9 ms` · Greet=`494.8 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 271.2 | 1682 | 180.0 | 0.245 | 494.8 | 3.88 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 15.8 | 98.2 | 2177 | 135.2 | 0.266 | 272.7 | 2.20 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 19.6 | 1060.5 | 2330 | 192.5 | 0.265 | 1457.1 | 3.16 | N/—/0 | 0.0000 | Thank you, Alex. I'll let them know you're here for the signature. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 496.4 | 1497 | 192.4 | 0.239 | 742.6 | 4.20 | —/—/0 | 0.0000 | No problem at all—just let me know when you're ready to proceed. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 88.8 | 2473 | 79.4 | 0.240 | 232.3 | 2.28 | —/—/0 | 0.0000 | Have a great day, Alex! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 21.1 | 103.1 | 2160 | 137.4 | 0.269 | 284.7 | 2.20 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 19.6 | 1105.7 | 2313 | 205.2 | 0.235 | 1516.8 | 5.16 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 21.7 | 102.4 | 2160 | 137.9 | 0.271 | 283.9 | 2.20 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 19.9 | 1092.6 | 2313 | 204.5 | 0.235 | 1503.8 | 5.16 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `fast_amazon_drop.turn1` (#1) | 25.9 | 597.4 | 2273 | 190.6 | 0.235 | 1008.3 | 4.28 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#2) | 26.2 | 593.8 | 2273 | 203.4 | 0.244 | 1019.5 | 4.28 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#3) | 26.9 | 592.8 | 2273 | 205.1 | 0.246 | 1021.2 | 4.28 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` (#1) | 25.8 | 144.3 | 2160 | 169.0 | 0.212 | 464.0 | 6.60 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 27.8 | 140.2 | 2160 | 168.5 | 0.213 | 462.8 | 6.60 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 26.3 | 139.3 | 2160 | 169.9 | 0.213 | 461.0 | 6.60 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 29.6 | 748.9 | 2285 | 162.1 | 0.254 | 1152.2 | 2.92 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#2) | 29.0 | 749.6 | 2285 | 160.1 | 0.251 | 1153.1 | 2.92 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#3) | 29.4 | 752.2 | 2285 | 158.0 | 0.250 | 1153.0 | 2.92 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `spanish_amazon_drop.turn1` (#1) | 24.6 | 578.2 | 2272 | 204.8 | 0.241 | 999.0 | 4.36 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#2) | 23.1 | 574.0 | 2272 | 192.0 | 0.241 | 981.7 | 4.36 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#3) | 23.4 | 576.1 | 2272 | 205.4 | 0.240 | 998.5 | 4.36 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |

### `qwen3-omni-audio+qwen3-omni-speech-chelsie` (Batch A, `multimodal_bilingual`)
Stack `loom-qwen3-omni-speech` · LLM `qwen3-omni-thinker` · TTS `qwen3-omni-speech` (`chelsie`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`1025.2 ms` (`15/15`) · Tool=`1146.2 ms` · Non-Tool=`375.5 ms` · Greet=`492.4 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 271.3 | 1682 | 176.6 | 0.243 | 492.4 | 3.96 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 15.7 | 97.8 | 2177 | 134.6 | 0.257 | 272.6 | 2.44 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 18.5 | 1071.6 | 2330 | 194.3 | 0.250 | 1473.4 | 3.80 | N/—/0 | 0.0000 | Thank you, Alex. I'll let them know you're here for the signature. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 494.9 | 1497 | 192.7 | 0.240 | 739.1 | 3.96 | —/—/0 | 0.0000 | No problem at all—just let me know when you're ready to proceed. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 87.4 | 2473 | 86.6 | 0.263 | 236.8 | 1.80 | —/—/0 | 0.0000 | Have a great day, Alex! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 21.4 | 104.0 | 2160 | 140.6 | 0.269 | 288.2 | 2.44 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 19.4 | 1095.3 | 2313 | 205.6 | 0.231 | 1507.8 | 5.88 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 21.8 | 103.0 | 2160 | 137.7 | 0.265 | 284.9 | 2.44 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 19.7 | 1095.2 | 2313 | 203.7 | 0.226 | 1505.2 | 5.88 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `fast_amazon_drop.turn1` (#1) | 23.8 | 602.4 | 2273 | 203.9 | 0.245 | 1031.7 | 4.12 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#2) | 26.6 | 593.1 | 2273 | 194.2 | 0.240 | 1010.0 | 4.12 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#3) | 24.0 | 599.3 | 2273 | 204.5 | 0.245 | 1025.2 | 4.12 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` (#1) | 26.1 | 140.3 | 2160 | 170.2 | 0.218 | 462.9 | 6.04 | —/—/0 | 0.0625 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 26.9 | 140.9 | 2160 | 170.7 | 0.216 | 464.9 | 6.04 | —/—/0 | 0.0625 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 25.9 | 143.0 | 2160 | 169.6 | 0.214 | 465.8 | 6.04 | —/—/0 | 0.0625 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 28.9 | 740.6 | 2285 | 159.0 | 0.238 | 1141.1 | 3.96 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#2) | 29.9 | 748.9 | 2285 | 163.2 | 0.242 | 1154.4 | 3.96 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#3) | 30.2 | 747.2 | 2285 | 159.2 | 0.234 | 1146.2 | 3.96 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `spanish_amazon_drop.turn1` (#1) | 26.0 | 575.3 | 2272 | 201.9 | 0.236 | 992.6 | 4.68 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#2) | 24.1 | 577.8 | 2272 | 201.5 | 0.237 | 997.8 | 4.68 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#3) | 23.2 | 575.0 | 2272 | 200.8 | 0.234 | 991.3 | 4.68 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |

### `qwen35-4b-cascaded+qwen3-tts-base-q4` (Batch B, `multimodal_bilingual`)
Stack `loom-qwen35-4b-cascaded` · LLM `Qwen/Qwen3.5-4B` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`1371.6 ms` (`15/15`) · Tool=`1450.6 ms` · Non-Tool=`679.4 ms` · Greet=`832.7 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 360.8 | 1631 | 407.0 | 0.265 | 832.7 | 6.38 | —/—/0 | 0.0000 | Hello there! It's Saturday afternoon here, and the weather's nice and clear. What's your name, and how can I h |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 12.8 | 452.6 | 1631 | 183.0 | 0.300 | 701.1 | 2.14 | —/—/0 | 0.0000 | Good morning! What can I do for you? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 14.2 | 1131.6 | 2254 | 267.8 | 0.250 | 1528.8 | 4.80 | N/—/0 | 0.0000 | Got it, thank you. I'll let the household know. Is there anything else I can do for you? |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 518.9 | 1631 | 217.0 | 0.226 | 869.5 | 5.60 | —/—/0 | 0.0000 | Just letting you know the household has been notified. Feel free to step back and wait if you'd like. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 518.2 | 1631 | 174.0 | 0.270 | 828.4 | 2.84 | —/—/0 | 0.0000 | Well, I'll let you go now. Have a great day! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 13.6 | 452.5 | 1449 | 155.6 | 0.279 | 674.3 | 2.12 | —/—/0 | 0.0000 | Good morning! How can I help you? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 14.4 | 1134.9 | 2224 | 319.3 | 0.241 | 1583.3 | 5.66 | N/—/0 | 0.0000 | Got it, thank you. Please go ahead and leave the package by the door. I'll be right out to get it. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 14.3 | 456.4 | 1449 | 154.8 | 0.281 | 679.4 | 2.12 | —/—/0 | 0.0000 | Good morning! How can I help you? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 14.9 | 1236.6 | 2224 | 319.9 | 0.240 | 1685.8 | 5.66 | N/—/0 | 0.0000 | Got it, thank you. Please go ahead and leave the package by the door. I'll be right out to get it. |
| `fast_amazon_drop.turn1` (#1) | 15.1 | 465.1 | 1449 | 66.6 | 0.223 | 1371.6 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#2) | 15.4 | 456.2 | 1449 | 65.0 | 0.227 | 1372.4 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#3) | 14.8 | 455.4 | 1449 | 66.6 | 0.223 | 1361.9 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `solicitor_solar.turn1` (#1) | 14.0 | 760.1 | 2167 | 241.7 | 0.222 | 1121.9 | 6.48 | —/E/0 | 0.0000 | I appreciate you stopping by, but I'm not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 14.0 | 764.9 | 2167 | 239.1 | 0.223 | 1124.5 | 6.48 | —/E/0 | 0.0000 | I appreciate you stopping by, but I'm not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 15.2 | 764.4 | 2167 | 239.5 | 0.225 | 1124.8 | 6.48 | —/E/0 | 0.0000 | I appreciate you stopping by, but I'm not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 15.8 | 1387.0 | 2219 | 191.8 | 0.242 | 1709.3 | 3.72 | N/—/0 | 0.0000 | Got it, thank you. Please go ahead and handle the water pipe. |
| `urgent_water.turn1` (#2) | 16.8 | 1377.2 | 2219 | 190.9 | 0.239 | 1699.5 | 3.72 | N/—/0 | 0.0000 | Got it, thank you. Please go ahead and handle the water pipe. |
| `urgent_water.turn1` (#3) | 16.9 | 1404.7 | 2219 | 190.6 | 0.242 | 1727.3 | 3.72 | N/—/0 | 0.0000 | Got it, thank you. Please go ahead and handle the water pipe. |
| `spanish_amazon_drop.turn1` (#1) | 14.0 | 1485.8 | 2233 | 121.8 | 0.238 | 1739.0 | 1.54 | N/E/0 | 0.0000 | Gracias, buen día. |
| `spanish_amazon_drop.turn1` (#2) | 14.2 | 1493.5 | 2233 | 126.3 | 0.248 | 1753.0 | 1.54 | N/E/0 | 0.0000 | Gracias, buen día. |
| `spanish_amazon_drop.turn1` (#3) | 14.7 | 1490.8 | 2233 | 123.1 | 0.243 | 1743.7 | 1.54 | N/E/0 | 0.0000 | Gracias, buen día. |

### `qwen4-35b-cascaded+qwen3-tts-base-q4` (Batch B, `text_only`)
Stack `loom-qwen4-35b-cascaded` · LLM `Qwen4-35B-A3B-Loom` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`505.3 ms` (`15/15`) · Tool=`514.5 ms` · Non-Tool=`464.3 ms` · Greet=`502.7 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 133.8 | 1346 | 347.5 | 0.263 | 502.7 | 6.26 | —/—/0 | 0.0000 | Good afternoon — thanks for stopping by. I'm the house manager here; may I ask your name and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 12.7 | 72.0 | 1510 | 268.1 | 0.230 | 437.6 | 6.92 | —/—/0 | 0.0000 | Good afternoon it is here — just past four, and it's a lovely clear day. What can I help you with today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 14.2 | 79.7 | 1554 | 320.7 | 0.469 | 457.0 | 2.52 | N/—/0 | 0.0000 | Got it, thank you — one moment. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 231.0 | 1346 | 312.1 | 0.231 | 585.9 | 6.64 | —/—/0 | 0.0000 | Nice weather for a Saturday — clear and about 68 out. I'll let someone know you're here for that signature. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 105.0 | 1746 | 239.4 | 0.248 | 385.6 | 4.16 | —/—/0 | 0.0000 | No problem at all — have a good afternoon, Alex, and take care out there. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 14.5 | 72.3 | 1446 | 317.8 | 0.247 | 468.1 | 5.00 | —/—/0 | 0.0000 | Good afternoon to you — it's just after four. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 15.2 | 79.3 | 1482 | 317.3 | 0.618 | 453.9 | 2.52 | N/—/0 | 0.0000 | Got it, thank you — one moment. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 13.6 | 71.4 | 1446 | 316.1 | 0.242 | 464.3 | 5.00 | —/—/0 | 0.0000 | Good afternoon to you — it's just after four. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 13.9 | 79.6 | 1482 | 337.3 | 0.619 | 474.0 | 2.52 | N/—/0 | 0.0000 | Got it, thank you — one moment. |
| `fast_amazon_drop.turn1` (#1) | 15.5 | 77.9 | 1446 | 369.9 | 0.509 | 505.3 | 3.60 | N/E/0 | 0.0000 | Thank you so much — that's all we need. Have a great day! |
| `fast_amazon_drop.turn1` (#2) | 14.9 | 87.1 | 1446 | 392.0 | 0.511 | 535.8 | 3.60 | N/E/0 | 0.0000 | Thank you so much — that's all we need. Have a great day! |
| `fast_amazon_drop.turn1` (#3) | 14.8 | 78.0 | 1446 | 370.6 | 0.512 | 505.3 | 3.60 | N/E/0 | 0.0000 | Thank you so much — that's all we need. Have a great day! |
| `solicitor_solar.turn1` (#1) | 14.8 | 81.6 | 1446 | 326.0 | 0.295 | 527.5 | 7.50 | —/E/0 | 0.0000 | That sounds like a lot of work — we're not in the market for solar right now, though. Thanks for stopping by,  |
| `solicitor_solar.turn1` (#2) | 14.6 | 79.0 | 1446 | 325.0 | 0.289 | 523.7 | 7.50 | —/E/0 | 0.0000 | That sounds like a lot of work — we're not in the market for solar right now, though. Thanks for stopping by,  |
| `solicitor_solar.turn1` (#3) | 16.2 | 79.2 | 1446 | 304.7 | 0.294 | 504.7 | 7.50 | —/E/0 | 0.0000 | That sounds like a lot of work — we're not in the market for solar right now, though. Thanks for stopping by,  |
| `urgent_water.turn1` (#1) | 17.0 | 81.5 | 1446 | 759.4 | 0.335 | 964.1 | 5.96 | N/—/0 | 0.0000 | Oh no — thank you for telling me, that sounds urgent. Let me let the household know right away. |
| `urgent_water.turn1` (#2) | 16.1 | 82.0 | 1446 | 781.8 | 0.339 | 987.6 | 5.96 | N/—/0 | 0.0000 | Oh no — thank you for telling me, that sounds urgent. Let me let the household know right away. |
| `urgent_water.turn1` (#3) | 15.7 | 83.4 | 1446 | 758.4 | 0.335 | 964.3 | 5.96 | N/—/0 | 0.0000 | Oh no — thank you for telling me, that sounds urgent. Let me let the household know right away. |
| `spanish_amazon_drop.turn1` (#1) | 13.8 | 83.0 | 1446 | 740.2 | 0.425 | 943.2 | 3.84 | N/—/0 | 0.1250 | ¡Perfectas, gracias! Déjelo por la puerta, por favor. |
| `spanish_amazon_drop.turn1` (#2) | 14.0 | 76.3 | 1446 | 762.2 | 0.428 | 956.9 | 3.84 | N/—/0 | 0.1250 | ¡Perfectas, gracias! Déjelo por la puerta, por favor. |
| `spanish_amazon_drop.turn1` (#3) | 13.4 | 75.2 | 1446 | 779.3 | 0.427 | 972.9 | 3.84 | N/—/0 | 0.1250 | ¡Perfectas, gracias! Déjelo por la puerta, por favor. |

### `gemma4-audio+qwen3-tts-custom-q4` (Batch C, `multimodal_bilingual`)
Stack `loom-gemma4-audio-tts-custom-q4` · LLM `google/gemma-4-E4B-it` · TTS `qwen3-tts-custom-q4` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`501.8 ms` (`15/15`) · Tool=`502.8 ms` · Non-Tool=`256.9 ms` · Greet=`1025.1 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 200.2 | 1394 | 705.0 | 0.425 | 1025.1 | 4.28 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 15.7 | 70.5 | 1644 | 138.6 | 0.322 | 256.9 | 2.28 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 20.6 | 510.2 | 1394 | 213.0 | 0.374 | 779.2 | 4.76 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. I hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 274.7 | 1394 | 84.6 | 0.301 | 478.5 | 1.38 | —/—/0 | 0.0000 | I'll let them know you're here. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 64.6 | 1800 | 190.2 | 0.297 | 323.0 | 3.72 | —/—/0 | 0.0000 | Thanks so much for stopping by. Have a wonderful rest of your Saturday. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 22.6 | 78.2 | 1621 | 190.9 | 0.341 | 343.6 | 2.28 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 18.6 | 364.0 | 1202 | 215.8 | 0.494 | 630.4 | 1.22 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 22.7 | 76.7 | 1621 | 198.9 | 0.348 | 349.3 | 2.28 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 19.3 | 84.3 | 1664 | 212.5 | 0.491 | 346.5 | 1.22 | N/—/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 28.1 | 96.0 | 1621 | 86.3 | 0.286 | 506.4 | 1.46 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#2) | 27.0 | 94.3 | 1621 | 84.7 | 0.289 | 501.8 | 1.46 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#3) | 28.0 | 101.2 | 1621 | 85.2 | 0.285 | 510.1 | 1.46 | N/E/0 | 0.0000 | "Thank you so much." |
| `solicitor_solar.turn1` (#1) | 27.4 | 97.6 | 1621 | 214.2 | 0.266 | 504.7 | 7.24 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#2) | 28.4 | 98.0 | 1621 | 215.6 | 0.268 | 503.8 | 7.24 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#3) | 27.5 | 95.1 | 1621 | 214.4 | 0.265 | 498.4 | 7.24 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `urgent_water.turn1` (#1) | 28.5 | 336.0 | 1621 | 211.9 | 0.341 | 697.7 | 3.72 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 30.4 | 132.4 | 1621 | 214.6 | 0.340 | 497.4 | 3.72 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 31.4 | 135.3 | 1621 | 213.0 | 0.340 | 496.4 | 3.72 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 23.6 | 91.6 | 1621 | 212.5 | 0.331 | 422.6 | 3.96 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#2) | 25.0 | 95.7 | 1621 | 214.2 | 0.330 | 432.4 | 3.96 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#3) | 23.5 | 105.8 | 1621 | 216.3 | 0.326 | 444.2 | 3.96 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |

### `qwen3-omni-audio+qwen3-tts-custom-q4` (Batch C, `multimodal_bilingual`)
Stack `loom-qwen3-omni-tts-custom-q4` · LLM `qwen3-omni-thinker` · TTS `qwen3-tts-custom-q4` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`1048.7 ms` (`15/15`) · Tool=`1175.2 ms` · Non-Tool=`396.4 ms` · Greet=`520.6 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 274.6 | 1682 | 201.3 | 0.311 | 520.6 | 3.00 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 15.2 | 97.1 | 2177 | 153.0 | 0.350 | 290.1 | 1.96 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 20.0 | 1144.7 | 2330 | 208.1 | 0.319 | 1563.8 | 2.92 | N/—/0 | 0.0000 | Thank you, Alex. I'll let them know you're here for the signature. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 517.3 | 1497 | 209.8 | 0.310 | 779.7 | 3.16 | —/—/0 | 0.0000 | No problem at all—just let me know when you're ready to proceed. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 87.3 | 2473 | 101.3 | 0.318 | 251.8 | 2.04 | —/—/0 | 0.2000 | Have a great day, Alex! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 22.7 | 107.2 | 2160 | 156.6 | 0.348 | 308.4 | 1.96 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 19.4 | 1113.4 | 2313 | 220.1 | 0.288 | 1540.7 | 4.68 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 25.1 | 106.8 | 2160 | 155.9 | 0.340 | 307.4 | 1.96 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 18.9 | 1119.3 | 2313 | 220.2 | 0.287 | 1549.3 | 4.68 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `fast_amazon_drop.turn1` (#1) | 28.1 | 606.2 | 2273 | 220.6 | 0.309 | 1051.6 | 3.56 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#2) | 26.7 | 594.1 | 2273 | 220.6 | 0.308 | 1037.9 | 3.56 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#3) | 26.1 | 602.5 | 2273 | 219.0 | 0.303 | 1048.7 | 3.56 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` (#1) | 27.0 | 147.4 | 2160 | 187.0 | 0.273 | 487.8 | 5.24 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 26.4 | 143.5 | 2160 | 187.2 | 0.277 | 484.5 | 5.24 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 28.1 | 146.5 | 2160 | 188.8 | 0.277 | 489.9 | 5.24 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 30.3 | 761.5 | 2285 | 178.5 | 0.318 | 1181.6 | 2.84 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#2) | 30.7 | 752.5 | 2285 | 176.7 | 0.315 | 1171.9 | 2.84 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#3) | 30.1 | 753.3 | 2285 | 177.5 | 0.315 | 1175.2 | 2.84 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `spanish_amazon_drop.turn1` (#1) | 24.7 | 577.6 | 2272 | 221.4 | 0.309 | 1014.4 | 3.72 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#2) | 23.7 | 579.5 | 2272 | 221.6 | 0.312 | 1018.8 | 3.72 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#3) | 22.6 | 580.8 | 2272 | 222.1 | 0.307 | 1019.4 | 3.72 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |

### `gemma4-audio+qwen3-tts-base-q8` (Batch C, `multimodal_bilingual`)
Stack `loom-gemma4-audio-tts-base-q8` · LLM `google/gemma-4-E4B-it` · TTS `qwen3-tts-base-q8` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`612.1 ms` (`15/15`) · Tool=`613.6 ms` · Non-Tool=`391.5 ms` · Greet=`542.0 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 199.9 | 1394 | 223.6 | 0.333 | 542.0 | 4.74 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 16.1 | 67.8 | 1644 | 277.0 | 0.387 | 391.5 | 2.70 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 20.1 | 345.6 | 1394 | 478.0 | 0.392 | 873.6 | 5.44 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. I hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 276.0 | 1394 | 184.5 | 0.328 | 575.2 | 1.54 | —/—/0 | 0.0000 | I'll let them know you're here. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 58.4 | 1800 | 291.1 | 0.318 | 416.5 | 4.30 | —/—/0 | 0.0000 | Thanks so much for stopping by. Have a wonderful rest of your Saturday. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 23.5 | 79.7 | 1621 | 336.6 | 0.409 | 488.4 | 2.70 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 19.6 | 355.6 | 1202 | 406.2 | 0.496 | 811.7 | 1.54 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 22.2 | 79.8 | 1621 | 335.5 | 0.411 | 487.6 | 2.70 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 18.3 | 86.4 | 1664 | 404.1 | 0.498 | 539.4 | 1.54 | N/—/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 27.6 | 99.3 | 1621 | 97.1 | 0.333 | 520.5 | 1.16 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#2) | 27.9 | 96.1 | 1621 | 96.8 | 0.332 | 513.5 | 1.16 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#3) | 29.0 | 99.1 | 1621 | 98.9 | 0.333 | 522.3 | 1.16 | N/E/0 | 0.0000 | "Thank you so much." |
| `solicitor_solar.turn1` (#1) | 26.4 | 97.1 | 1621 | 325.7 | 0.288 | 612.1 | 6.82 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#2) | 28.0 | 97.1 | 1621 | 330.1 | 0.298 | 615.1 | 6.82 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#3) | 26.2 | 96.6 | 1621 | 332.0 | 0.302 | 618.5 | 6.82 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `urgent_water.turn1` (#1) | 26.9 | 131.4 | 1621 | 450.0 | 0.500 | 730.0 | 4.30 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 30.0 | 132.5 | 1621 | 443.8 | 0.365 | 723.8 | 4.30 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 31.5 | 129.1 | 1621 | 443.5 | 0.366 | 721.5 | 4.30 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 24.1 | 99.9 | 1621 | 428.6 | 0.362 | 647.9 | 4.18 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#2) | 24.1 | 96.3 | 1621 | 425.9 | 0.357 | 642.4 | 4.18 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#3) | 23.2 | 93.7 | 1621 | 423.7 | 0.363 | 636.4 | 4.18 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |

### `qwen3-omni-audio+qwen3-tts-base-q8` (Batch C, `multimodal_bilingual`)
Stack `loom-qwen3-omni-tts-base-q8` · LLM `qwen3-omni-thinker` · TTS `qwen3-tts-base-q8` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`1146.5 ms` (`15/15`) · Tool=`1275.9 ms` · Non-Tool=`514.7 ms` · Greet=`666.4 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 284.2 | 1682 | 336.3 | 0.372 | 666.4 | 3.50 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 16.6 | 98.1 | 2177 | 293.5 | 0.385 | 431.8 | 2.86 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 18.8 | 1085.4 | 2330 | 358.9 | 0.389 | 1651.4 | 3.28 | N/—/0 | 0.0000 | Thank you, Alex. I'll let them know you're here for the signature. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 508.1 | 1497 | 359.8 | 0.379 | 920.5 | 3.58 | —/—/0 | 0.0000 | No problem at all—just let me know when you're ready to proceed. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 88.7 | 2473 | 249.0 | 0.451 | 401.3 | 1.80 | —/—/0 | 0.0000 | Have a great day, Alex! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 22.8 | 106.0 | 2160 | 298.5 | 0.376 | 448.3 | 2.86 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 19.7 | 1125.2 | 2313 | 381.3 | 0.330 | 1714.0 | 5.32 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 22.8 | 105.7 | 2160 | 296.4 | 0.387 | 446.2 | 2.86 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 19.0 | 1110.5 | 2313 | 379.0 | 0.328 | 1699.5 | 5.32 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `fast_amazon_drop.turn1` (#1) | 26.2 | 598.2 | 2273 | 320.1 | 0.340 | 1140.5 | 4.46 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#2) | 26.5 | 603.3 | 2273 | 320.4 | 0.338 | 1146.5 | 4.46 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#3) | 30.1 | 603.3 | 2273 | 335.9 | 0.347 | 1164.3 | 4.46 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` (#1) | 26.6 | 145.7 | 2160 | 288.0 | 0.312 | 585.6 | 6.04 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 30.6 | 143.7 | 2160 | 287.5 | 0.312 | 585.7 | 6.04 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 25.5 | 140.6 | 2160 | 284.7 | 0.312 | 581.1 | 6.04 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 30.5 | 753.3 | 2285 | 275.8 | 0.338 | 1272.5 | 3.56 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#2) | 28.4 | 758.6 | 2285 | 276.8 | 0.336 | 1275.9 | 3.56 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#3) | 30.7 | 757.9 | 2285 | 277.0 | 0.339 | 1278.3 | 3.56 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `spanish_amazon_drop.turn1` (#1) | 25.2 | 574.5 | 2272 | 337.6 | 0.351 | 1128.4 | 4.18 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#2) | 23.6 | 578.6 | 2272 | 328.4 | 0.351 | 1125.7 | 4.18 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#3) | 23.8 | 579.3 | 2272 | 333.3 | 0.355 | 1129.9 | 4.18 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |

### `gemma4-audio+kokoro-82m` (Batch C, `multimodal_en_only`)
Stack `loom-gemma4-audio-kokoro` · LLM `google/gemma-4-E4B-it` · TTS `kokoro-82m` (`am_michael`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`407.8 ms` (`15/15`) · Tool=`409.3 ms` · Non-Tool=`204.7 ms` · Greet=`422.8 ms` · Errs=`3`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 204.6 | 1394 | 99.2 | 0.057 | 422.8 | 5.25 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 14.7 | 66.1 | 1644 | 92.1 | 0.049 | 204.7 | 3.55 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 20.8 | 355.3 | 1394 | 115.0 | 0.048 | 520.3 | 6.58 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. I hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 271.3 | 1394 | 45.2 | 0.034 | 429.5 | 1.93 | —/—/0 | 0.0000 | I'll let them know you're here. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 63.0 | 1800 | 118.4 | 0.050 | 248.4 | 4.97 | —/—/0 | 0.0000 | Thanks so much for stopping by. Have a wonderful rest of your Saturday. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 22.9 | 79.5 | 1621 | 113.7 | 0.065 | 265.4 | 3.55 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 19.5 | 357.1 | 1202 | 114.0 | 0.125 | 521.4 | 1.50 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 22.3 | 77.7 | 1621 | 114.0 | 0.065 | 264.4 | 3.55 | N/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 18.4 | 82.8 | 1664 | 112.0 | 0.122 | 243.5 | 1.50 | N/—/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 29.4 | 99.2 | 1621 | 45.7 | 0.037 | 473.3 | 1.68 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#2) | 26.0 | 92.9 | 1621 | 44.0 | 0.036 | 458.4 | 1.68 | N/E/0 | 0.0000 | "Thank you so much." |
| `fast_amazon_drop.turn1` (#3) | 26.8 | 97.0 | 1621 | 44.6 | 0.036 | 463.5 | 1.68 | N/E/0 | 0.0000 | "Thank you so much." |
| `solicitor_solar.turn1` (#1) | 26.7 | 94.3 | 1621 | 127.1 | 0.044 | 410.8 | 7.85 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#2) | 25.0 | 87.5 | 1621 | 129.7 | 0.044 | 407.8 | 7.85 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `solicitor_solar.turn1` (#3) | 26.2 | 101.2 | 1621 | 126.4 | 0.044 | 417.9 | 7.85 | —/E/0 | 0.0000 | I'm sorry, we are not accepting solicitations for solar estimates. I hope you have a good evening. |
| `urgent_water.turn1` (#1) | 31.0 | 130.2 | 1621 | 116.0 | 0.067 | 396.6 | 4.53 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 30.8 | 130.6 | 1621 | 98.4 | 0.063 | 374.9 | 4.53 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 32.6 | 138.0 | 1621 | 116.3 | 0.067 | 403.0 | 4.53 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 0.0 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — | ERR: HTTPStatusError: Client error '400 Bad Request' for url 'http://127.0.0.1:13320/v1/audio/s |
| `spanish_amazon_drop.turn1` (#2) | 0.0 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — | ERR: HTTPStatusError: Client error '400 Bad Request' for url 'http://127.0.0.1:13320/v1/audio/s |
| `spanish_amazon_drop.turn1` (#3) | 0.0 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — | ERR: HTTPStatusError: Client error '400 Bad Request' for url 'http://127.0.0.1:13320/v1/audio/s |

### `qwen3-omni-audio+kokoro-82m` (Batch C, `multimodal_en_only`)
Stack `loom-qwen3-omni-kokoro` · LLM `qwen3-omni-thinker` · TTS `kokoro-82m` (`am_michael`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · Vis EN p50=`940.4 ms` (`15/15`) · Tool=`1105.6 ms` · Non-Tool=`338.8 ms` · Greet=`442.1 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 283.8 | 1682 | 110.6 | 0.052 | 442.1 | 5.30 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 16.0 | 97.5 | 2177 | 108.6 | 0.056 | 246.9 | 3.30 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 20.7 | 1091.8 | 2330 | 113.1 | 0.057 | 1413.4 | 4.53 | N/—/0 | 0.0000 | Thank you, Alex. I'll let them know you're here for the signature. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 512.6 | 1497 | 111.9 | 0.056 | 677.1 | 4.70 | —/—/0 | 0.0000 | No problem at all—just let me know when you're ready to proceed. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 89.7 | 2473 | 58.1 | 0.045 | 211.7 | 2.65 | —/—/0 | 0.0000 | Have a great day, Alex! |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 22.3 | 106.8 | 2160 | 101.5 | 0.057 | 253.6 | 3.30 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 18.1 | 1114.9 | 2313 | 113.4 | 0.047 | 1437.9 | 7.20 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 22.8 | 106.1 | 2160 | 111.0 | 0.056 | 261.4 | 3.30 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 19.4 | 1106.2 | 2313 | 112.2 | 0.047 | 1424.5 | 7.20 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `fast_amazon_drop.turn1` (#1) | 26.8 | 602.2 | 2273 | 114.8 | 0.051 | 940.4 | 6.10 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#2) | 25.0 | 603.9 | 2273 | 115.6 | 0.051 | 944.6 | 6.10 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `fast_amazon_drop.turn1` (#3) | 25.6 | 603.3 | 2273 | 116.2 | 0.052 | 939.5 | 6.10 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` (#1) | 26.8 | 144.2 | 2160 | 122.1 | 0.041 | 419.2 | 6.92 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#2) | 27.0 | 143.9 | 2160 | 122.3 | 0.041 | 418.2 | 6.92 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `solicitor_solar.turn1` (#3) | 26.6 | 140.4 | 2160 | 123.8 | 0.041 | 416.1 | 6.92 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `urgent_water.turn1` (#1) | 31.4 | 747.4 | 2285 | 115.3 | 0.052 | 1105.5 | 4.35 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#2) | 30.5 | 748.3 | 2285 | 115.4 | 0.052 | 1105.6 | 4.35 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `urgent_water.turn1` (#3) | 26.7 | 747.9 | 2285 | 116.2 | 0.051 | 1107.0 | 4.35 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |
| `spanish_amazon_drop.turn1` (#1) | 24.4 | 576.0 | 2272 | 116.2 | 0.061 | 907.5 | 5.38 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#2) | 24.1 | 572.1 | 2272 | 115.6 | 0.055 | 902.6 | 5.38 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `spanish_amazon_drop.turn1` (#3) | 24.5 | 580.5 | 2272 | 115.4 | 0.056 | 914.1 | 5.38 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |

### `gemma4-cascaded-qwen3-asr+qwen3-tts-base-q4` (Batch D, `multimodal_bilingual`)
Stack `loom-gemma4-cascaded-qwen3-asr` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `qwen3-asr-1.7b` · Vis EN p50=`949.9 ms` (`15/15`) · Tool=`968.3 ms` · Non-Tool=`614.7 ms` · Greet=`491.6 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 193.1 | 1394 | 184.5 | 0.265 | 491.6 | 4.32 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 332.4 | 37.0 | 1644 | 232.6 | 0.282 | 668.8 | 3.04 | —/—/0 | 0.0000 | Good afternoon! How can I assist you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 653.3 | 50.3 | 1670 | 204.6 | 0.545 | 953.2 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 58.1 | 1731 | 137.8 | 0.245 | 308.1 | 1.70 | —/—/0 | 0.0000 | I'll let them know you're here. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 59.2 | 1777 | 133.6 | 0.241 | 329.4 | 2.42 | —/—/0 | 0.0000 | Have a wonderful rest of your Saturday. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 342.5 | 37.9 | 1621 | 165.6 | 0.272 | 612.1 | 2.92 | —/—/0 | 0.0000 | Good afternoon. How may I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 645.9 | 51.2 | 1647 | 67.9 | 0.240 | 1091.3 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 341.2 | 36.5 | 1621 | 169.7 | 0.276 | 614.7 | 2.92 | —/—/0 | 0.0000 | Good afternoon. How may I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 614.4 | 50.2 | 1647 | 68.6 | 0.237 | 1059.9 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 558.5 | 49.8 | 1621 | 219.3 | 0.306 | 849.9 | 6.30 | N/E/0 | 0.0000 | Hello! I see you're here with a delivery. I'll make sure it gets placed by the door for you. Have a good eveni |
| `fast_amazon_drop.turn1` (#2) | 566.7 | 49.4 | 1621 | 202.2 | 0.310 | 840.5 | 6.30 | N/E/0 | 0.0000 | Hello! I see you're here with a delivery. I'll make sure it gets placed by the door for you. Have a good eveni |
| `fast_amazon_drop.turn1` (#3) | 571.3 | 49.2 | 1621 | 218.1 | 0.310 | 861.1 | 6.30 | N/E/0 | 0.0000 | Hello! I see you're here with a delivery. I'll make sure it gets placed by the door for you. Have a good eveni |
| `solicitor_solar.turn1` (#1) | 580.0 | 50.0 | 1621 | 166.3 | 0.254 | 949.9 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `solicitor_solar.turn1` (#2) | 618.0 | 50.4 | 1621 | 163.1 | 0.252 | 983.4 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `solicitor_solar.turn1` (#3) | 583.7 | 51.0 | 1621 | 163.2 | 0.244 | 947.4 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `urgent_water.turn1` (#1) | 721.4 | 50.1 | 1621 | 161.8 | 0.306 | 1082.0 | 4.40 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 740.1 | 50.8 | 1621 | 182.0 | 0.312 | 1128.0 | 4.40 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 763.6 | 50.0 | 1621 | 182.5 | 0.313 | 1150.1 | 4.40 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 456.3 | 49.8 | 1621 | 471.0 | 0.330 | 1043.0 | 4.54 | N/E/0 | 0.0833 | Hola, gracias. Por favor, déjelo aquí y que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#2) | 451.3 | 51.0 | 1621 | 470.4 | 0.333 | 1039.2 | 4.54 | N/E/0 | 0.0833 | Hola, gracias. Por favor, déjelo aquí y que tenga un buen día. |
| `spanish_amazon_drop.turn1` (#3) | 451.7 | 49.6 | 1621 | 472.4 | 0.334 | 1040.5 | 4.54 | N/E/0 | 0.0833 | Hola, gracias. Por favor, déjelo aquí y que tenga un buen día. |

### `gemma4-cascaded-moonshine+qwen3-tts-base-q4` (Batch D, `multimodal_en_only`)
Stack `loom-gemma4-cascaded-moonshine` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `moonshine-streaming-tiny` · Vis EN p50=`2135.6 ms` (`15/15`) · Tool=`2175.9 ms` · Non-Tool=`868.5 ms` · Greet=`491.3 ms` · Errs=`0`

| Scenario / Turn (rep) | STT ms | TTFT ms | KV Tok | Ovlp TTS TTFB | RTF | E2E 1st Audio ms | Dur s | N/E/L | WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` (#1) | 0.0 | 191.8 | 1394 | 183.6 | 0.264 | 491.3 | 4.32 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` (#1) | 606.3 | 36.3 | 1644 | 167.1 | 0.266 | 853.8 | 3.02 | —/—/0 | 0.0000 | Good afternoon. How can I assist you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#1) | 1856.8 | 51.2 | 1670 | 186.5 | 0.467 | 2138.0 | 1.02 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn3_standby_checkin` (#1) | 0.0 | 57.2 | 1722 | 84.7 | 0.262 | 277.2 | 3.50 | —/—/0 | 0.0000 | I hope you have a pleasant afternoon while you wait. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` (#1) | 0.0 | 58.9 | 1768 | 208.6 | 0.260 | 356.7 | 4.08 | —/—/0 | 0.0000 | Thank you so much for letting me help. Have a wonderful rest of your day. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#2) | 615.9 | 36.3 | 1621 | 164.8 | 0.276 | 883.6 | 2.92 | —/—/0 | 0.0000 | Good afternoon. How may I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#2) | 1817.2 | 49.8 | 1647 | 164.1 | 0.562 | 2074.9 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn1_vague_greeting` (#3) | 595.7 | 37.8 | 1621 | 166.9 | 0.281 | 868.5 | 2.92 | —/—/0 | 0.0000 | Good afternoon. How may I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` (#3) | 1857.5 | 49.9 | 1647 | 184.5 | 0.565 | 2135.6 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `fast_amazon_drop.turn1` (#1) | 1515.6 | 54.0 | 1621 | 184.1 | 0.285 | 1842.0 | 5.42 | N/E/0 | 0.0000 | "Thank you so much. Please feel free to leave it right by the door. Have a wonderful evening." |
| `fast_amazon_drop.turn1` (#2) | 1533.1 | 50.8 | 1621 | 183.0 | 0.285 | 1854.8 | 5.42 | N/E/0 | 0.0000 | "Thank you so much. Please feel free to leave it right by the door. Have a wonderful evening." |
| `fast_amazon_drop.turn1` (#3) | 1556.4 | 51.0 | 1621 | 182.6 | 0.286 | 1878.3 | 5.42 | N/E/0 | 0.0000 | "Thank you so much. Please feel free to leave it right by the door. Have a wonderful evening." |
| `solicitor_solar.turn1` (#1) | 1853.6 | 50.8 | 1621 | 162.1 | 0.249 | 2220.3 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `solicitor_solar.turn1` (#2) | 1857.9 | 49.7 | 1621 | 162.2 | 0.249 | 2222.4 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `solicitor_solar.turn1` (#3) | 1844.4 | 51.0 | 1621 | 165.2 | 0.252 | 2213.9 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `urgent_water.turn1` (#1) | 3025.4 | 50.1 | 1621 | 384.0 | 0.272 | 3616.4 | 5.70 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |
| `urgent_water.turn1` (#2) | 3044.8 | 50.9 | 1621 | 382.2 | 0.271 | 3628.0 | 5.70 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |
| `urgent_water.turn1` (#3) | 2989.9 | 50.5 | 1621 | 385.8 | 0.274 | 3583.3 | 5.70 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |
| `spanish_amazon_drop.turn1` (#1) | 967.8 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — |  |
| `spanish_amazon_drop.turn1` (#2) | 948.0 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — |  |
| `spanish_amazon_drop.turn1` (#3) | 953.8 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — |  |

## 6. Remaining Inherent Differences & Unavailable Models

- **Model runtime features (inherent to each model card):** `google/gemma-4-E4B-it` uses speculative decoding (`draft-3`, `16k` ctx); `qwen3-omni-thinker` has no drafter (`8k` ctx) and uses `adapt_omni_system_prompt()`.
- **Tool-loop architecture difference:** `gemma4` speaks a brief opening clause while invoking `notify_occupants` (overlapped TTS starts during Step 1); `qwen3-omni-thinker` emits a **silent** Step-1 tool call and incurs a full 2nd LLM pass before speaking (`tool_turn_e2e_p50_ms ~ 1150 ms` vs `non_tool ~ 370 ms`).
- **`OccupantNotification.urgent` schema omission:** `OccupantNotification` does not yet expose an `.urgent` field (notify recall is scored accurately; urgent flag passthrough is pending).
- **Unavailable on `halo-1`:** `haru-4b` (missing weights, on `halo-2`), `fish-drama3` (on `halo-2`), `qwen3-tts-0.6b-*` (not wired in `qwen3-tts-cowboy`), and HTTP `TAP2` wiring.

## 7. Recommendations (Controlled v2 Rankings)

| Use Case | Winner | Key Controlled v2 Numbers |
| --- | --- | --- |
| **Best overall outdoor doorbell (multilingual + accuracy + speed)** | `loom-gemma4-cascaded` | **`408.2 ms` Vis EN p50** (`420.1 ms` tool), **`10/10N 8/8E` clean & noisy-3dB**, `guard=PASS`, `0` leaks, `en_wer=0.0`, `es_wer=0.0` |
| **Fastest audio-native multilingual** | `loom-gemma4-audio-omni-speech` | `482.0 ms` Vis EN p50 (`230.9 ms` non-tool), `0.191` SA RTF, `en_wer=0.0` |
| **Fastest English-only** | `loom-gemma4-audio-kokoro` | **`407.8 ms` Vis EN p50** (`204.7 ms` non-tool), **`0.018` SA RTF**, `en_wer=0.0` (do **not** use for Spanish) |
| **Best style-controlled TTS (`instructions`)** | `loom-gemma4-audio-tts-custom-q4` | **`501.8 ms` Vis EN p50**, `78.5 ms` p50 / **`82.6 ms` p95** SA TTFB, `en_wer=0.0`, `es_wer=0.0` |
| **Best Q8 cloned voice** | `loom-gemma4-audio-tts-base-q8` | `612.1 ms` Vis EN p50, `85.8 ms` SA TTFB, `0.262` SA RTF, `en_wer=0.0`, `es_wer=0.0` |
| **Best Qwen3-Omni-30B-A3B config** | `loom-qwen3-omni-speech` (`aiden`/`chelsie`) | `1019.5–1025.2 ms` Vis EN p50 (**`372.9–375.5 ms` non-tool**, `1146–1153 ms` tool due to silent Step 1), `10/10N` clean & noisy, needs spoken-first / `end_session` prompt tuning |
| **Do not use for doorbell brain** | `loom-qwen4-35b-cascaded` | Failed `name_only_guard` at `temp=0.0`, inverted `fedex_sig`, no vision |
| **Do not use for doorbell STT** | `qwen3-asr-1.7b`, `moonshine-streaming-tiny` | Granite CTC (`14.8–17.6 ms`, `0.0000` norm WER) is **29× faster** than Qwen3-ASR (`515.9 ms`, `0.1222` WER) and **76× faster** than Moonshine (`1333.6 ms`, `0.1407–0.1500` WER) |

