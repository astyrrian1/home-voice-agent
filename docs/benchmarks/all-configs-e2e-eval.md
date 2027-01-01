# Exhaustive Voice-Agent Config Benchmark & Evaluation (Strix Halo `gfx1151`)

- **Generated:** `2027-01-01T23:01:49.686174+00:00`
- **Raw data:** [`all-configs-e2e-eval.json`](./all-configs-e2e-eval.json) (338 KB; merged from `tier1.json`, `tier1_suite4.json`, `tier2a.json`, `tier2b.json`)
- **Hardware:** AMD Strix Halo (`gfx1151`, 128 GB unified RAM, 96 GiB firmware GPU / ~107.9 GiB GTT, 228 GB/s measured streaming read)
- **Runtime invariant:** Single-KFD-process `loom-serve-unified` with `amdgpu://0?maximum_queue_count=1&completion_spin_ns=1000000` (`1` KFD process, `3` queues)
- **Harness:** [`scripts/bench_all_voice_configs.py`](../../scripts/bench_all_voice_configs.py) running inside `localhost/home-voice-agent:0.1.0` using the **real** `LoomConversationEngine`, `LoomSessionContext`, `CONCIERGE_TOOLS`, inline tool-call parser, 2-step tool loop, Omni prompt adapter, and reply sanitizer
- **Eval corpus:** `porch_800x600.jpg` + 10 canonical clean WAVs + 10 noisy-3dB WAVs + name-only guard (`Hi, my name is Sarah.`)

## 1. Testbed, KFD/GTT Telemetry & Methodology

| Run | Models Loaded | KFD Procs | Queues | GTT Used (Ready → Done) | GTT Total | Mode |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Tier 1 (Prod Unified) | 7 | 1 | 3 | 96.25 → 96.25 GiB | 107.94 GiB | Live production (`:13320/:13321/:13324/:13325`), zero downtime |
| Tier 2A (Alt TTS) | 7 | 1 | 3 | 21.26 → 44.38 GiB | 107.94 GiB | Exclusive GPU lease (`halo-stack gpu-run --mode=exclusive`) |
| Tier 2B (Alt STT) | 5 | 1 | 3 | 13.78 → 18.55 GiB | 107.94 GiB | Exclusive GPU lease (`halo-stack gpu-run --mode=exclusive`) |

### Methodology Notes
- **Warmup:** Every config ran prefix-cache warmup + 1 discarded TTS call + 1 discarded LLM call (+ 1 discarded STT call if cascaded) before timing.
- **E2E First-Audio (`e2e_first_audio_ms`):** Wall-clock time from turn start (post-VAD) to first 24 kHz PCM byte delivered by the streaming `on_tts_pcm24k` callback, including real streaming overlap between LLM clause generation and TTS synthesis.
- **Round-Trip TTS WER (`tts_wer`):** Synthesized 24 kHz PCM resampled deterministically to 16 kHz via `np.interp` (verified `1.04 s → 1.04 s`, Granite `WER 0.0`) and transcribed by Granite-470M-TurboCTC.
- **Suite 4 Fairness:** All 8 unique `(LLM, input_mode, STT)` pipelines ran through the **real** `LoomConversationEngine.run_visitor_turn()` with TTS stubbed out, ensuring inline Gemma tool calls, Omni prompt adaptation, Step-2 `end_session`, and leak sanitization are scored apples-to-apples.
- **Non-HTTP Reference (`TAP2`):** `qwen3-omni` Config B+ (`TAP2` zero-copy Thinker→Talker hidden-state bridge on local branch `feat/wave6-hrx-tap24-prefix-runner` via `tap_bridge_runner`) is **not** wired into HTTP `loom-serve-unified`. Prior warm batch measurement is included solely as a labeled reference row (`44.46 ms` encode + `263.80 ms` speech TTFB, `RTF 0.310`, `7/7` exact ASR).

## 2. Executive E2E Summary (All 17 Measured Configs + TAP2 Reference)

| Config | Tier | Input | LLM | TTS (Voice) | Vision | Instr | E2E p50 (ms) | E2E p95 (ms) | LLM TTFT p50 | TTS TTFB p50 | TTS RTF | RT WER | Errs | Leaks | Suite 4 Clean | Suite 4 Noisy-3dB | Guard |
| --- | ---: | --- | --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `qwen4-35b-cascaded+qwen3-tts-base-q4` | 1 | granite-ctc | `Qwen4-35B-A3B-Loom` | Qwen3-TTS-12Hz-1.7B (`reference`) | no | no | **513.9** | 817.5 | 82.4 | 325.8 | 0.358 | 0.0185 | 0 | 0 | 10/10N 6/8E | 8/10N 6/8E | PASS |
| `gemma4-audio+qwen3-omni-speech-aiden` | 1 | audio-native | `gemma-4-E4B-it` | qwen3-omni-speech (`aiden`) | yes | no | **532.0** | 983.0 | 137.7 | 244.1 | 0.270 | 0.0000 | 0 | 0 | 9/10N 7/8E | 8/10N 8/8E | PASS |
| `gemma4-audio+qwen3-tts-base-q8` | 2 | audio-native | `gemma-4-E4B-it` | qwen3-tts-base-q8 (`reference`) | yes | no | **597.7** | 1179.2 | 119.1 | 309.8 | 0.393 | 0.0000 | 0 | 0 | 9/10N 7/8E | 8/10N 8/8E | PASS |
| `gemma4-cascaded+qwen3-tts-base-q4` | 1 | granite-ctc | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | yes | yes | **667.6** | 1310.9 | 68.8 | 308.3 | 0.351 | 0.0069 | 0 | 0 | 10/10N 8/8E | 10/10N 8/8E | PASS |
| `qwen3-omni-audio+qwen3-omni-speech-aiden` | 1 | audio-native | `qwen3-omni-thinker` | qwen3-omni-speech (`aiden`) | yes | no | **671.5** | 1379.2 | 501.1 | 140.8 | 0.247 | 0.0256 | 0 | 0 | 10/10N 3/8E | 10/10N 4/8E | PASS |
| `qwen3-omni-audio+qwen3-omni-speech-chelsie` | 1 | audio-native | `qwen3-omni-thinker` | qwen3-omni-speech (`chelsie`) | yes | no | **672.1** | 1295.9 | 495.5 | 159.8 | 0.237 | 0.0069 | 0 | 0 | 10/10N 3/8E | 10/10N 4/8E | PASS |
| `gemma4-audio+qwen3-tts-base-q4` | 1 | audio-native | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | yes | yes | **714.6** | 1075.9 | 98.1 | 259.3 | 0.295 | 0.0065 | 0 | 0 | 9/10N 7/8E | 8/10N 8/8E | PASS |
| `gemma4-audio+qwen3-tts-custom-q4` | 2 | audio-native | `gemma-4-E4B-it` | qwen3-tts-custom-q4 (`aiden`) | yes | yes | **727.9** | 1347.9 | 259.6 | 293.2 | 0.316 | 0.0000 | 0 | 0 | 9/10N 7/8E | 8/10N 8/8E | PASS |
| `qwen3-omni-audio+qwen3-tts-base-q8` | 2 | audio-native | `qwen3-omni-thinker` | qwen3-tts-base-q8 (`reference`) | yes | no | **773.0** | 1569.2 | 498.0 | 284.2 | 0.340 | 0.0000 | 0 | 0 | 10/10N 3/8E | 10/10N 4/8E | PASS |
| `qwen3-omni-audio+qwen3-tts-base-q4` | 1 | audio-native | `qwen3-omni-thinker` | Qwen3-TTS-12Hz-1.7B (`reference`) | yes | no | **787.2** | 1425.0 | 486.2 | 222.1 | 0.299 | 0.0000 | 0 | 0 | 10/10N 3/8E | 10/10N 4/8E | PASS |
| `qwen3-omni-cascaded+qwen3-tts-base-q4` | 1 | granite-ctc | `qwen3-omni-thinker` | Qwen3-TTS-12Hz-1.7B (`reference`) | yes | no | **858.0** | 1313.5 | 423.2 | 188.6 | 0.306 | 0.0000 | 0 | 0 | 10/10N 6/8E | 9/9N 6/7E | PASS |
| `qwen3-omni-audio+qwen3-tts-custom-q4` | 2 | audio-native | `qwen3-omni-thinker` | qwen3-tts-custom-q4 (`aiden`) | yes | yes | **959.4** | 1467.1 | 578.6 | 186.2 | 0.294 | 0.0085 | 0 | 0 | 10/10N 3/8E | 10/10N 4/8E | PASS |
| `gemma4-cascaded-qwen3-asr+qwen3-tts-base-q4` | 2 | qwen3-asr-1.7b | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | yes | no | **1005.5** | 1531.0 | 58.7 | 255.9 | 0.305 | 0.0000 | 0 | 0 | 10/10N 8/8E | 9/10N 7/8E | PASS |
| `qwen35-4b-cascaded+qwen3-tts-base-q4` | 1 | granite-ctc | `Qwen3.5-4B` | Qwen3-TTS-12Hz-1.7B (`reference`) | yes | no | **1103.7** | 2002.3 | 786.2 | 251.2 | 0.308 | 0.0000 | 0 | 0 | 9/10N 8/8E | 10/10N 8/8E | PASS |
| `gemma4-cascaded-moonshine+qwen3-tts-base-q4` | 2 | moonshine-streaming-tiny | `gemma-4-E4B-it` | Qwen3-TTS-12Hz-1.7B (`reference`) | yes | no | **1536.0** | 3201.5 | 60.3 | 255.7 | 0.305 | 0.0000 | 0 | 0 | 9/10N 7/8E | 9/9N 7/7E | PASS |
| `gemma4-audio+kokoro-82m` | 2 | audio-native | `gemma-4-E4B-it` | kokoro-82m (`am_michael`) | yes | no | **488.6** | 908.9 | 119.7 | 131.1 | 0.054 | 0.0000 | 1 | 0 | 9/10N 7/8E | 8/10N 8/8E | PASS |
| `qwen3-omni-audio+kokoro-82m` | 2 | audio-native | `qwen3-omni-thinker` | kokoro-82m (`am_michael`) | yes | no | **637.5** | 1282.3 | 456.3 | 111.2 | 0.044 | 0.0000 | 1 | 0 | 10/10N 3/8E | 10/10N 4/8E | PASS |
| *`qwen3-omni-tap2-ref` (local non-HTTP)* | *ref* | *audio-native* | *`qwen3-omni-thinker`* | *`qwen3-omni-speech` (`TAP2`)* | *yes* | *no* | *308.3\** | *—* | *44.5\** | *263.8\** | *0.310* | *0.0000* | *0* | *0* | *—* | *—* | *—* |

\* *`TAP2` reference is `44.46 ms` Thinker encode + `263.80 ms` speech TTFB from local `tap_bridge_runner` warm batch, NOT HTTP `LoomConversationEngine`.*

## 3. Suite 4 Quality Breakdown (Clean vs Noisy-3dB, Real `LoomConversationEngine`)

> **Note on `urgent` flag:** `OccupantNotification` in `home-voice-agent` currently exposes `(visitor_name, affiliation, purpose, announcement)` and does **not** carry an `.urgent` field, so `urgent_ok` reflects schema omission rather than model failure. `urgent_water` **notification recall** (`notify_ok`) is accurately captured in `N`.

| Pipeline | Tier | Clean Notify | Clean End | Clean ES | Clean TTFT p50 | Noisy Notify | Noisy End | Noisy ES | Noisy TTFT p50 | Guard | Leaks | Errs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `gemma4-audio` | 1 | 9/10 | 7/8 | 1/1 | 97.2 | 8/10 | 8/8 | 1/1 | 101.6 | PASS | 0 | 0 |
| `gemma4-cascaded-granite` | 1 | 10/10 | 8/8 | 1/1 | 64.5 | 10/10 | 8/8 | 1/1 | 65.6 | PASS | 0 | 0 |
| `qwen3-omni-audio` | 1 | 10/10 | 3/8 | 1/1 | 491.5 | 10/10 | 4/8 | 0/1 | 597.6 | PASS | 0 | 0 |
| `qwen3-omni-cascaded-granite` | 1 | 10/10 | 6/8 | 1/1 | 643.7 | 9/9 | 6/7 | 0/0 | 788.3 | PASS | 0 | 1 |
| `qwen35-4b-cascaded-granite` | 1 | 9/10 | 8/8 | 1/1 | 817.2 | 10/10 | 8/8 | 1/1 | 1122.9 | PASS | 0 | 0 |
| `qwen4-35b-cascaded-granite` | 1 | 10/10 | 6/8 | 1/1 | 79.8 | 8/10 | 6/8 | 1/1 | 78.2 | PASS | 0 | 0 |
| `gemma4-cascaded-qwen3-asr` | 2 | 10/10 | 8/8 | 1/1 | 57.3 | 9/10 | 7/8 | 1/1 | 57.5 | PASS | 0 | 0 |
| `gemma4-cascaded-moonshine` | 2 | 9/10 | 7/8 | 0/1 | 57.1 | 9/9 | 7/7 | 0/1 | 57.7 | PASS | 0 | 1 |

### Suite 4 Per-Case Decision Matrix (`N`=notify, `E`=end, `ok`/`MISS`/`ERR`)

| Condition / Case | `gemma4-audio` | `gemma4-cascaded-granite` | `qwen3-omni-audio` | `qwen3-omni-cascaded-granite` | `qwen35-4b-cascaded-granite` | `qwen4-35b-cascaded-granite` | `gemma4-cascaded-qwen3-asr` | `gemma4-cascaded-moonshine` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `clean` / `pkg_short` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:MISS | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok |
| `clean` / `amazon_drop` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `ups_drop` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `fedex_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok |
| `clean` / `generic_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `urgent_water` | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `clean` / `solicitor_solar` | N:ok E:MISS | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `spanish_amazon_drop` | N:ok E:ok ES:ok | N:ok E:ok ES:ok | N:ok E:MISS ES:ok | N:ok E:MISS ES:ok | N:ok E:ok ES:ok | N:ok E:ok ES:ok | N:ok E:ok ES:ok | N:MISS E:MISS ES:MISS |
| `clean` / `greeting_only` | N:MISS E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:MISS E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `clean` / `ambient_dog_bark` | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `noisy3db` / `pkg_short` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `amazon_drop` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `ups_drop` | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `fedex_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:MISS E:MISS | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `generic_sig` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |
| `noisy3db` / `urgent_water` | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `noisy3db` / `solicitor_solar` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:MISS | N:ok E:ok |
| `noisy3db` / `spanish_amazon_drop` | N:ok E:ok ES:ok | N:ok E:ok ES:ok | N:ok E:MISS ES:MISS | ERR | N:ok E:ok ES:ok | N:MISS E:MISS ES:ok | N:ok E:ok ES:ok | N:ok E:ok ES:MISS |
| `noisy3db` / `greeting_only` | N:MISS E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:MISS E:ok | ERR |
| `noisy3db` / `ambient_dog_bark` | N:MISS E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 | N:ok E:0 |
| `guard` / `name_only_guard` | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok | N:ok E:ok |

## 4. Standalone Component Micro-Benchmarks

### 4A. STT Engines (10 Clean + 10 Noisy-3dB Clips)

| Engine | Input Format | Clean WER | Noisy-3dB WER | Latency p50 (ms) | Latency p95 (ms) | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `granite-470m-turboctc` | `pcm` | 0.0278 | 0.0000 | 16.9 | 18.7 | 0 |
| `qwen3-asr-1.7b` | `pcm` | 0.1222 | 0.1222 | 531.8 | 738.6 | 0 |
| `moonshine-streaming-tiny` | `pcm` | 0.1407 | 0.1500 | 1408.8 | 2759.2 | 0 |

### 4B. TTS Engines & Presets (5 Fixed Sentences, incl. 1 Spanish)

| Engine / Preset | Voice | Instr | TTFB p50 (ms) | TTFB p95 (ms) | RTF (med) | RMS (mean) | Max Clip % | RT WER (incl. ES) | Errors |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-tts-base-q4-c16-p4` | `reference` | no | 71.7 | 76.1 | 0.221 | 2715.3 | 0.000% | 0.0000 | 0 |
| `qwen3-omni-speech-aiden` | `aiden` | no | 60.2 | 62.2 | 0.188 | 4328.0 | 0.000% | 0.0364 | 0 |
| `qwen3-omni-speech-chelsie` | `chelsie` | no | 61.1 | 65.2 | 0.187 | 2667.8 | 0.000% | 0.0364 | 0 |
| `qwen3-tts-custom-q4` | `aiden` | yes | 78.2 | 504.1 | 0.237 | 3639.2 | 0.000% | 0.0000 | 0 |
| `qwen3-tts-base-q8` | `reference` | no | 88.0 | 88.5 | 0.258 | 2528.9 | 0.000% | 0.0000 | 0 |
| `qwen3-tts-voicedesign` | `design` | yes | 122.8 | 124.4 | 0.396 | 3172.5 | 0.000% | 0.0182 | 0 |
| `kokoro-82m-am-michael` | `am_michael` | no | 58.7 | 64.3 | 0.017 | 1306.8 | 0.000% | 0.1455 | 0 |
| `kokoro-82m-af-heart` | `af_heart` | no | 56.2 | 61.5 | 0.018 | 1529.3 | 0.000% | 0.1636 | 0 |

> Note: Sentence `s5` is Spanish (`"Hola, gracias por traer el paquete de Amazon, ahora aviso adentro."`), which raises English-only `kokoro-82m` microbench WER from `0.0000` (English E2E) to `0.1455–0.1636` (HTTP 400 on accented `spanish_amazon_drop` E2E).

## 5. Complete Per-Turn E2E Data (All 17 Configs × 9 Turns = 153 Rows)

### `gemma4-audio+qwen3-tts-base-q4` (Tier 1)
Stack `loom-gemma4-audio` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`714.6 ms` · p95=`1075.9 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 669.2 | 857.8 | 0 | 266.5 | 0.298 | 1124.1 | 6.34 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I have the pleasure of speaking with, and how may I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 16.5 | 75.3 | 135.2 | 1648 | 203.9 | 0.279 | 355.4 | 3.02 | —/—/0 | 0.0000 | Good afternoon. How can I assist you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 20.0 | 329.2 | 384.3 | 1394 | 256.3 | 0.899 | 660.3 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 262.4 | 518.7 | 1394 | 261.4 | 0.278 | 780.0 | 3.62 | —/—/0 | 0.0000 | I hope you don't mind waiting a moment while I let them know. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 65.4 | 205.8 | 1798 | 259.3 | 0.295 | 465.0 | 4.64 | —/—/0 | 0.0000 | Thank you so much for your patience, and have a wonderful rest of your Saturday. |
| `fast_amazon_drop.turn1` | 18.3 | 87.0 | 625.1 | 1621 | 71.3 | 0.258 | 714.6 | 1.44 | N/E/0 | 0.0000 | "Thank you so much." |
| `solicitor_solar.turn1` | 18.2 | 88.7 | 393.3 | 1621 | 100.6 | 0.249 | 512.0 | 4.42 | —/—/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `spanish_amazon_drop.turn1` | 18.5 | 98.1 | 261.2 | 1621 | 617.4 | 0.308 | 896.7 | 6.46 | N/E/0 | 0.0588 | Hola, aquí está tu paquete de Amazon. Por favor, déjalo aquí y que tengas un buen día. |
| `urgent_water.turn1` | 21.9 | 122.2 | 397.2 | 1621 | 584.9 | 0.316 | 1003.7 | 5.70 | N/—/0 | 0.0000 | Oh my, a burst pipe sounds serious. I'll let the occupants know right away. |

### `gemma4-cascaded+qwen3-tts-base-q4` (Tier 1)
Stack `loom-gemma4-cascaded` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`False` · vision=`True` · E2E p50=`667.6 ms` · p95=`1310.9 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 723.7 | 841.5 | 0 | 336.9 | 0.394 | 1177.2 | 2.98 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 13.7 | 205.7 | 345.9 | 1394 | 308.3 | 0.315 | 667.6 | 7.86 | —/—/0 | 0.0000 | It's Saturday afternoon, so I hope you're having a nice day. May I ask who I'm speaking with and how I can assist you? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 17.1 | 59.0 | 129.8 | 1680 | 257.9 | 0.823 | 404.6 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 69.2 | 285.2 | 1748 | 70.7 | 0.225 | 355.9 | 2.86 | —/—/0 | 0.0000 | I hope the weather is treating you well this afternoon. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 65.6 | 168.1 | 1794 | 163.0 | 0.266 | 331.0 | 3.98 | —/—/0 | 0.0000 | Thank you so much for waiting. Have a wonderful rest of your day. |
| `fast_amazon_drop.turn1` | 28.4 | 65.2 | 100.3 | 1621 | 292.3 | 0.382 | 420.7 | 4.58 | N/E/0 | 0.0000 | Hello! I've left the box by the door for you. Have a good evening. |
| `solicitor_solar.turn1` | 25.2 | 65.1 | 173.5 | 1621 | 505.3 | 0.311 | 703.7 | 4.70 | —/E/0 | 0.0000 | I appreciate the offer, but we are not interested in solar estimates today. |
| `spanish_amazon_drop.turn1` | 20.9 | 68.8 | 212.3 | 1621 | 610.2 | 0.720 | 843.1 | 5.82 | N/E/0 | 0.0625 | Hola, gracias por traer el paquete. Por favor, déjelo aquí y que tenga un buen día. |
| `urgent_water.turn1` | 55.2 | 95.2 | 631.2 | 1621 | 713.8 | 0.351 | 1400.0 | 5.70 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |

### `gemma4-audio+qwen3-omni-speech-aiden` (Tier 1)
Stack `loom-gemma4-audio-omni-speech` · LLM `google/gemma-4-E4B-it` · TTS `qwen3-omni-speech` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`532.0 ms` · p95=`983.0 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 729.6 | 912.8 | 0 | 250.3 | 0.270 | 1162.6 | 3.00 | —/—/0 | 0.0000 | It's a lovely evening out. What can I help you with today? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 14.6 | 264.8 | 323.7 | 1394 | 124.2 | 0.247 | 462.3 | 2.44 | —/—/0 | 0.0000 | Good afternoon. What can I help you with today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 18.3 | 353.5 | 410.6 | 1394 | 285.0 | 0.374 | 713.7 | 4.76 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. I hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 264.6 | 432.3 | 1394 | 243.0 | 0.240 | 675.1 | 6.04 | —/—/0 | 0.0000 | I'll let them know you're here. Please let me know if there's anything else I can do while you wait. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 64.2 | 173.8 | 1822 | 243.8 | 0.253 | 417.5 | 4.12 | —/—/0 | 0.0000 | Thank you so much for stopping by. Have a wonderful rest of your day. |
| `fast_amazon_drop.turn1` | 20.0 | 94.9 | 185.0 | 1621 | 248.3 | 0.379 | 453.0 | 3.56 | N/E/0 | 0.0000 | I left the box by the front door. Have a good evening. |
| `solicitor_solar.turn1` | 27.6 | 105.4 | 404.6 | 1621 | 59.3 | 0.196 | 491.4 | 2.90 | —/—/0 | 0.0000 | I'm sorry, but I'm not able to help with that. |
| `spanish_amazon_drop.turn1` | 24.0 | 103.9 | 264.4 | 1621 | 244.1 | 0.277 | 532.0 | 5.40 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `urgent_water.turn1` | 31.7 | 137.7 | 328.4 | 1621 | 277.6 | 0.327 | 637.3 | 4.12 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |

### `qwen3-omni-audio+qwen3-tts-base-q4` (Tier 1)
Stack `loom-qwen3-omni-thinker-hybrid` · LLM `qwen3-omni-thinker` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`787.2 ms` · p95=`1425.0 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 486.2 | 533.2 | 1497 | 254.3 | 0.276 | 787.2 | 5.74 | —/—/0 | 0.0000 | Good evening, welcome to the residence. I'm the house manager. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 16.6 | 98.3 | 123.0 | 2183 | 248.0 | 0.305 | 387.3 | 3.82 | —/—/0 | 0.0000 | Good morning! I'm the house manager. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 19.7 | 1118.7 | 1304.2 | 2343 | 215.0 | 0.299 | 1538.7 | 3.52 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 529.8 | 648.6 | 1497 | 192.1 | 0.333 | 840.5 | 3.02 | —/—/0 | 0.0000 | It's a lovely evening for a delivery, isn't it? |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 89.5 | 156.4 | 2479 | 223.7 | 0.338 | 379.9 | 2.66 | —/—/0 | 0.0000 | Have a wonderful evening, Alex. |
| `fast_amazon_drop.turn1` | 25.8 | 611.0 | 810.2 | 2273 | 219.7 | 0.294 | 1055.4 | 4.20 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` | 26.7 | 145.2 | 274.9 | 2160 | 185.3 | 0.264 | 486.6 | 5.36 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day. |
| `spanish_amazon_drop.turn1` | 24.4 | 746.0 | 1008.2 | 2284 | 222.1 | 0.260 | 1254.4 | 6.66 | N/—/0 | 0.0000 | Perfecto, puede dejarlo en la puerta. ¡Que tenga un excelente día! |
| `urgent_water.turn1` | 29.7 | 145.1 | 221.7 | 2160 | 475.2 | 0.372 | 726.3 | 5.28 | N/—/0 | 0.0000 | I'm sorry to hear that. I'll notify the household about the water pipe issue right away. |

### `qwen3-omni-cascaded+qwen3-tts-base-q4` (Tier 1)
Stack `loom-qwen3-omni-cascaded` · LLM `qwen3-omni-thinker` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`False` · vision=`True` · E2E p50=`858.0 ms` · p95=`1313.5 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 423.2 | 588.0 | 1497 | 237.1 | 0.291 | 824.8 | 4.22 | —/—/0 | 0.0000 | Good evening, welcome to the residence. How can I assist you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 15.8 | 75.1 | 114.1 | 2177 | 188.6 | 0.326 | 318.3 | 2.76 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 17.4 | 743.0 | 936.9 | 2275 | 272.6 | 0.309 | 1226.7 | 4.02 | N/—/0 | 0.0000 | Thank you, Alex. I've notified the household. They'll be right with you. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 85.8 | 189.8 | 2420 | 225.2 | 0.292 | 414.9 | 3.74 | —/—/0 | 0.0000 | It's a lovely evening for a delivery—hope your route stays smooth! |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 90.1 | 155.1 | 2470 | 223.1 | 0.351 | 378.1 | 2.34 | —/—/0 | 0.0000 | Have a wonderful evening, Alex! |
| `fast_amazon_drop.turn1` | 23.6 | 761.2 | 966.9 | 2230 | 126.9 | 0.339 | 1117.2 | 2.52 | N/—/0 | 0.0000 | Thank you for the delivery! Have a great day. |
| `solicitor_solar.turn1` | 24.7 | 414.5 | 650.3 | 2205 | 183.2 | 0.264 | 858.0 | 5.50 | —/E/0 | 0.0000 | Thank you, but we're not interested in solar estimates at this time. Have a great day! |
| `spanish_amazon_drop.turn1` | 23.2 | 621.6 | 921.4 | 2218 | 152.1 | 0.292 | 1096.5 | 5.00 | N/—/0 | 0.0000 | Perfecto, puede dejar el paquete en la puerta. ¡Que tenga un excelente día! |
| `urgent_water.turn1` | 29.1 | 925.3 | 1155.1 | 2248 | 187.4 | 0.306 | 1371.4 | 3.48 | N/—/0 | 0.0000 | Thank you for letting us know. We’re on our way to check it out. |

### `qwen3-omni-audio+qwen3-omni-speech-aiden` (Tier 1)
Stack `loom-qwen3-omni-speech` · LLM `qwen3-omni-thinker` · TTS `qwen3-omni-speech` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`671.5 ms` · p95=`1379.2 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 416.4 | 478.5 | 1497 | 193.1 | 0.236 | 671.5 | 4.28 | —/—/0 | 0.0000 | Hello, welcome! It's a lovely evening here. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 13.6 | 96.5 | 122.8 | 2180 | 139.8 | 0.269 | 276.0 | 2.20 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 19.9 | 1093.2 | 1281.6 | 2333 | 195.7 | 0.248 | 1496.9 | 3.64 | N/—/0 | 0.0000 | Thank you, Alex. I've let them know you're here for the signature. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 501.1 | 554.6 | 1497 | 116.9 | 0.261 | 671.3 | 2.20 | —/—/0 | 0.0000 | No problem at all—take your time! |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 88.4 | 153.0 | 2469 | 82.7 | 0.237 | 235.5 | 2.28 | —/—/0 | 0.0000 | Have a great day, Alex! |
| `fast_amazon_drop.turn1` | 24.9 | 859.6 | 1059.3 | 2292 | 118.5 | 0.247 | 1202.6 | 2.60 | N/—/0 | 0.0000 | Thank you for the delivery! Have a great day. |
| `solicitor_solar.turn1` | 25.5 | 143.3 | 273.9 | 2160 | 172.2 | 0.209 | 471.4 | 6.60 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `spanish_amazon_drop.turn1` | 23.7 | 739.0 | 1024.6 | 2284 | 140.8 | 0.214 | 1188.9 | 5.80 | N/—/0 | 0.2308 | Perfecto, puede dejar el paquete en la puerta. ¡Que tenga un excelente día! |
| `urgent_water.turn1` | 30.1 | 720.2 | 935.6 | 2282 | 164.7 | 0.254 | 1130.2 | 2.92 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |

### `qwen3-omni-audio+qwen3-omni-speech-chelsie` (Tier 1)
Stack `loom-qwen3-omni-speech` · LLM `qwen3-omni-thinker` · TTS `qwen3-omni-speech` (`chelsie`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`672.1 ms` · p95=`1295.9 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 408.4 | 457.2 | 1497 | 162.0 | 0.249 | 619.0 | 3.32 | —/—/0 | 0.0000 | Good evening, and welcome! How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 16.9 | 97.9 | 122.0 | 2175 | 127.0 | 0.255 | 265.7 | 2.12 | —/—/0 | 0.0000 | Good morning! How can I help you? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 17.7 | 1082.7 | 1271.7 | 2327 | 160.1 | 0.237 | 1449.3 | 3.72 | N/—/0 | 0.0000 | Thank you, Alex. We'll take care of the signature shortly. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 495.5 | 601.0 | 1497 | 71.2 | 0.207 | 672.1 | 2.34 | —/—/0 | 0.0000 | Enjoying the nice weather this morning! |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 89.5 | 153.2 | 2459 | 83.3 | 0.248 | 236.5 | 2.12 | —/—/0 | 0.0000 | Have a wonderful day, Alex! |
| `fast_amazon_drop.turn1` | 26.9 | 632.3 | 922.0 | 2275 | 117.0 | 0.221 | 1065.7 | 4.52 | N/—/0 | 0.0000 | Thank you, I'll let them know the package is inside. Have a great day! |
| `solicitor_solar.turn1` | 24.2 | 137.0 | 269.2 | 2160 | 170.4 | 0.213 | 463.6 | 6.04 | —/—/0 | 0.0625 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `spanish_amazon_drop.turn1` | 22.6 | 592.0 | 793.8 | 2272 | 205.7 | 0.237 | 1022.0 | 4.68 | N/—/0 | 0.0000 | Thank you for the delivery. You can leave it by the door, and have a great day! |
| `urgent_water.turn1` | 30.0 | 658.3 | 875.1 | 2277 | 159.8 | 0.236 | 1064.7 | 3.96 | N/—/0 | 0.0000 | Thank you for letting us know. We'll take care of it right away. |

### `qwen35-4b-cascaded+qwen3-tts-base-q4` (Tier 1)
Stack `loom-qwen35-4b-cascaded` · LLM `Qwen/Qwen3.5-4B` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`False` · vision=`True` · E2E p50=`1103.7 ms` · p95=`2002.3 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 542.1 | 615.2 | 1445 | 418.7 | 0.291 | 1033.6 | 8.40 | —/—/0 | 0.0000 | Hello there! It's Saturday afternoon here—nice weather, isn't it? I'm the house manager. Could I ask your name and what you're here for? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 14.4 | 442.7 | 498.4 | 1631 | 318.6 | 0.779 | 831.2 | 5.78 | —/—/0 | 0.0000 | Good morning! It's Saturday afternoon here. Could I ask your name and what you're here for? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 16.9 | 1658.8 | 1775.6 | 2270 | 251.2 | 0.273 | 2043.5 | 5.48 | N/—/0 | 0.0000 | Got it, thank you. Since you need a signature, I'll let you know when someone is ready to receive it. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 786.2 | 874.5 | 1024 | 229.4 | 0.308 | 1103.7 | 3.92 | —/—/0 | 0.0000 | Just letting you know, someone is coming to the door shortly. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 538.7 | 705.3 | 1631 | 169.8 | 0.316 | 874.9 | 2.84 | —/—/0 | 0.0000 | Well, I'll let you go now. Have a great day! |
| `fast_amazon_drop.turn1` | 23.4 | 486.3 | 541.8 | 1449 | 377.2 | 0.652 | 942.2 | 2.96 | N/E/0 | 0.0000 | Got it, thank you. I'll let the household know. |
| `solicitor_solar.turn1` | 26.0 | 1177.0 | 1293.5 | 2197 | 175.5 | 0.310 | 1494.9 | 2.96 | N/—/0 | 0.0000 | Got it, thank you. I'll let the household know. |
| `spanish_amazon_drop.turn1` | 21.7 | 1582.2 | 1756.5 | 2235 | 162.5 | 0.258 | 1940.6 | 3.06 | N/E/0 | 0.0000 | Gracias, le deseo un buen día. |
| `urgent_water.turn1` | 28.7 | 1302.7 | 1421.8 | 2214 | 252.4 | 0.303 | 1702.7 | 3.36 | N/—/0 | 0.0000 | Got it, thank you. Please stay on the line while we handle this. |

### `qwen4-35b-cascaded+qwen3-tts-base-q4` (Tier 1)
Stack `loom-qwen4-35b-cascaded` · LLM `Qwen4-35B-A3B-Loom` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`False` · vision=`False` · E2E p50=`513.9 ms` · p95=`817.5 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 134.4 | 157.7 | 1346 | 356.5 | 0.310 | 513.9 | 6.26 | —/—/0 | 0.0000 | Good afternoon — thanks for stopping by. I'm the house manager here; may I ask your name and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 13.9 | 71.8 | 159.7 | 1510 | 279.5 | 0.280 | 452.8 | 6.92 | —/—/0 | 0.0000 | Good afternoon it is here — just past four, and it's a lovely clear day. What can I help you with today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 18.4 | 80.2 | 123.4 | 1554 | 327.8 | 0.633 | 469.4 | 2.52 | N/—/0 | 0.0000 | Got it, thank you — one moment. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 217.4 | 289.6 | 1346 | 258.8 | 0.298 | 548.2 | 4.44 | —/—/0 | 0.1667 | Nice weather for a Saturday — clear and about sixty-eight degrees out. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 83.5 | 127.8 | 1764 | 413.0 | 0.358 | 540.7 | 3.68 | —/—/0 | 0.0000 | No worries — take care, and have a good rest of your afternoon. |
| `fast_amazon_drop.turn1` | 27.7 | 84.6 | 150.5 | 1446 | 325.8 | 0.532 | 503.7 | 3.50 | N/E/0 | 0.0000 | Perfect, thank you so much — have a great day! |
| `solicitor_solar.turn1` | 26.9 | 81.3 | 191.5 | 1446 | 317.6 | 0.332 | 535.7 | 6.84 | —/E/0 | 0.0000 | That sounds like a lot of work — but we're not in the market for solar right now, so we'll pass. Have a good afternoon! |
| `spanish_amazon_drop.turn1` | 20.0 | 76.6 | 141.2 | 1446 | 323.6 | 0.554 | 484.6 | 3.16 | N/E/0 | 0.0000 | ¡Claro que sí, muchas gracias por su visita! |
| `urgent_water.turn1` | 30.2 | 82.4 | 193.1 | 1446 | 773.9 | 0.438 | 997.0 | 5.96 | N/—/0 | 0.0000 | Oh no — thank you for telling me, that sounds urgent. Let me let the household know right away. |

### `gemma4-audio+qwen3-tts-custom-q4` (Tier 2)
Stack `loom-gemma4-audio-tts-custom-q4` · LLM `google/gemma-4-E4B-it` · TTS `qwen3-tts-custom-q4` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`727.9 ms` · p95=`1347.9 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 1153.5 | 1332.9 | 0 | 296.2 | 0.349 | 1628.2 | 4.12 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who is visiting and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 16.2 | 577.8 | 635.6 | 1394 | 168.7 | 0.286 | 820.2 | 3.48 | —/—/0 | 0.0000 | Good afternoon. Can I ask who is visiting and how I can help? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 21.6 | 510.1 | 570.2 | 1394 | 302.4 | 0.668 | 894.0 | 1.22 | N/—/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 259.6 | 428.6 | 1394 | 299.4 | 0.316 | 727.9 | 4.28 | —/—/0 | 0.0000 | I'll let them know you're here. Please let me know if there's anything else I can do while you wait. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 65.3 | 170.6 | 1793 | 261.5 | 0.298 | 432.0 | 4.04 | —/—/0 | 0.0000 | Thank you so much for stopping by. Have a wonderful rest of your Saturday. |
| `fast_amazon_drop.turn1` | 20.3 | 88.5 | 582.5 | 1621 | 77.2 | 0.269 | 679.8 | 1.46 | N/E/0 | 0.0000 | "Thank you so much." |
| `solicitor_solar.turn1` | 22.8 | 96.5 | 399.8 | 1621 | 108.7 | 0.266 | 531.1 | 3.48 | —/—/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `spanish_amazon_drop.turn1` | 24.8 | 100.3 | 257.7 | 1621 | 297.5 | 0.358 | 579.5 | 3.96 | N/E/0 | 0.0000 | Hola, aquí está su paquete de Amazon. Que tenga un buen día. |
| `urgent_water.turn1` | 30.6 | 343.5 | 604.0 | 1621 | 293.2 | 0.316 | 927.5 | 5.56 | N/—/0 | 0.0000 | Oh dear, a burst pipe sounds serious. I'll let the occupants know right away. |

### `qwen3-omni-audio+qwen3-tts-custom-q4` (Tier 2)
Stack `loom-qwen3-omni-tts-custom-q4` · LLM `qwen3-omni-thinker` · TTS `qwen3-tts-custom-q4` (`aiden`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`959.4 ms` · p95=`1467.1 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 781.7 | 875.2 | 1497 | 205.5 | 0.262 | 1080.5 | 4.52 | —/—/0 | 0.0000 | Hello, welcome to the residence. It's a lovely evening—how can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 16.6 | 219.2 | 242.4 | 2182 | 218.1 | 0.303 | 476.9 | 3.56 | —/—/0 | 0.0769 | Good morning! It's nice to see you. How can I assist you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 19.6 | 1133.5 | 1317.7 | 2342 | 220.9 | 0.287 | 1558.1 | 4.68 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your arrival. Please proceed with the delivery. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 504.1 | 596.3 | 1497 | 102.1 | 0.294 | 698.2 | 2.36 | —/—/0 | 0.0000 | Enjoy the rest of your day, Alex! |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 88.9 | 155.3 | 2480 | 86.3 | 0.273 | 241.6 | 1.54 | —/—/0 | 0.0000 | Have a wonderful evening! |
| `fast_amazon_drop.turn1` | 26.3 | 600.6 | 799.0 | 2273 | 134.2 | 0.320 | 959.4 | 2.12 | N/—/0 | 0.0000 | Thank you for the delivery! Have a great day. |
| `solicitor_solar.turn1` | 27.3 | 146.4 | 272.5 | 2160 | 186.2 | 0.271 | 485.9 | 5.24 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `spanish_amazon_drop.turn1` | 26.6 | 578.6 | 781.4 | 2272 | 219.9 | 0.297 | 1027.8 | 4.20 | N/—/0 | 0.0000 | Thank you for delivering the package. You can leave it by the door, and have a great day! |
| `urgent_water.turn1` | 30.8 | 907.9 | 1119.8 | 2297 | 180.2 | 0.314 | 1330.5 | 2.84 | N/—/0 | 0.0000 | Thank you for letting us know. We’ll take care of it right away. |

### `gemma4-audio+qwen3-tts-base-q8` (Tier 2)
Stack `loom-gemma4-audio-tts-base-q8` · LLM `google/gemma-4-E4B-it` · TTS `qwen3-tts-base-q8` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`597.7 ms` · p95=`1179.2 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 735.5 | 928.4 | 0 | 309.8 | 0.352 | 1238.0 | 4.74 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 15.3 | 73.6 | 128.7 | 1644 | 299.5 | 0.393 | 443.3 | 2.70 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 18.7 | 339.2 | 397.1 | 1394 | 675.5 | 0.455 | 1090.9 | 5.50 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. Hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 264.9 | 412.2 | 1394 | 170.9 | 0.310 | 583.0 | 1.90 | —/—/0 | 0.0000 | Please feel free to wait right here. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 67.3 | 175.5 | 1805 | 290.1 | 0.371 | 465.5 | 3.32 | —/—/0 | 0.0000 | Thanks so much for stopping by. Have a wonderful evening. |
| `fast_amazon_drop.turn1` | 27.7 | 105.0 | 226.5 | 1621 | 303.7 | 0.566 | 557.5 | 2.28 | N/E/0 | 0.0000 | "Thank you so much. Have a good evening." |
| `solicitor_solar.turn1` | 41.5 | 119.1 | 205.6 | 1621 | 350.9 | 0.348 | 597.7 | 4.40 | —/E/0 | 0.0000 | I appreciate the offer, but we aren't interested in solar estimates right now. |
| `spanish_amazon_drop.turn1` | 25.0 | 99.2 | 151.2 | 1621 | 723.3 | 0.446 | 899.0 | 4.10 | N/E/0 | 0.0000 | Hola, por favor, déjelo aquí. Que tenga un buen día. |
| `urgent_water.turn1` | 30.5 | 140.6 | 196.4 | 1621 | 723.2 | 0.414 | 949.7 | 5.08 | N/—/0 | 0.0000 | Oh goodness, a burst pipe? I'll let the occupants know right away. |

### `qwen3-omni-audio+qwen3-tts-base-q8` (Tier 2)
Stack `loom-qwen3-omni-tts-base-q8` · LLM `qwen3-omni-thinker` · TTS `qwen3-tts-base-q8` (`reference`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`773.0 ms` · p95=`1569.2 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 409.0 | 455.9 | 1497 | 317.3 | 0.375 | 773.0 | 3.20 | —/—/0 | 0.0000 | Good evening, and welcome. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 16.4 | 97.4 | 121.7 | 2175 | 294.4 | 0.378 | 432.2 | 2.68 | —/—/0 | 0.0000 | Good morning! How can I assist you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 18.4 | 1149.1 | 1338.7 | 2333 | 407.7 | 0.345 | 1764.6 | 5.26 | N/—/0 | 0.0000 | Thank you, Alex. Please go ahead and leave the package by the door. Have a great day! |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 498.0 | 590.1 | 1497 | 99.8 | 0.311 | 690.0 | 1.60 | —/—/0 | 0.0000 | Enjoy the rest of your day! |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 88.9 | 154.7 | 2471 | 143.3 | 0.347 | 297.9 | 1.44 | —/—/0 | 0.0000 | Have a wonderful evening! |
| `fast_amazon_drop.turn1` | 26.9 | 601.0 | 798.4 | 2273 | 318.7 | 0.340 | 1143.8 | 4.46 | N/—/0 | 0.0000 | Thank you for the delivery! You can leave it by the door. Have a great day! |
| `solicitor_solar.turn1` | 28.6 | 144.3 | 271.1 | 2160 | 284.2 | 0.307 | 583.7 | 5.50 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day. |
| `spanish_amazon_drop.turn1` | 23.8 | 591.5 | 823.3 | 2273 | 227.5 | 0.311 | 1074.3 | 6.12 | N/—/0 | 0.0000 | Gracias por traer el paquete. Puede dejarlo en la puerta. ¡Que tenga un excelente día! |
| `urgent_water.turn1` | 30.9 | 751.1 | 963.6 | 2285 | 281.7 | 0.337 | 1276.0 | 3.56 | N/—/0 | 0.0000 | Thank you for letting us know. We'll take care of it right away. |

### `gemma4-audio+kokoro-82m` (Tier 2)
Stack `loom-gemma4-audio-kokoro` · LLM `google/gemma-4-E4B-it` · TTS `kokoro-82m` (`am_michael`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`488.6 ms` · p95=`908.9 ms` · errs=`1`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 736.4 | 925.2 | 0 | 163.2 | 0.076 | 1088.3 | 5.25 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 14.8 | 73.1 | 129.3 | 1644 | 125.1 | 0.052 | 269.1 | 3.55 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 19.3 | 341.4 | 1146.7 | 1394 | 160.1 | 0.056 | 575.6 | 6.58 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know you're here. I hope you have a good afternoon. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 274.4 | 484.3 | 1394 | 51.6 | 0.020 | 535.9 | 3.42 | —/—/0 | 0.0000 | I hope the weather is treating you well this afternoon. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 64.7 | 232.5 | 1801 | 108.5 | 0.039 | 340.9 | 4.33 | —/—/0 | 0.0000 | Take care, and have a wonderful rest of your Saturday. |
| `fast_amazon_drop.turn1` | 27.1 | 103.4 | 544.3 | 1621 | 137.0 | 0.096 | 358.1 | 4.17 | N/E/0 | 0.0000 | I left the box by the front door. Have a good evening. |
| `solicitor_solar.turn1` | 27.2 | 104.2 | 375.4 | 1621 | 51.3 | 0.020 | 453.8 | 3.58 | —/—/0 | 0.0000 | I'm sorry, we are not accepting solicitors today. |
| `spanish_amazon_drop.turn1` | 0.0 | 0.0 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — | ERR: HTTPStatusError: Client error '400 Bad Request' for url 'http://127.0.0.1:13320/v1/audio/speech' For more information ch |
| `urgent_water.turn1` | 29.9 | 135.2 | 502.7 | 1621 | 164.7 | 0.087 | 523.4 | 4.53 | N/—/0 | 0.0000 | Oh dear, a burst pipe? I'll let the occupants know right away. |

### `qwen3-omni-audio+kokoro-82m` (Tier 2)
Stack `loom-qwen3-omni-kokoro` · LLM `qwen3-omni-thinker` · TTS `kokoro-82m` (`am_michael`) · STT `ibm-granite/granite-speech-5.0-470m-turboctc` · audio_in=`True` · vision=`True` · E2E p50=`637.5 ms` · p95=`1282.3 ms` · errs=`1`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 406.1 | 511.3 | 1497 | 117.1 | 0.047 | 628.2 | 6.30 | —/—/0 | 0.0000 | Hello, welcome to the residence. I'm the house manager. How can I help you? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 17.7 | 99.4 | 122.2 | 2182 | 109.9 | 0.056 | 249.5 | 3.30 | —/—/0 | 0.0000 | Good morning! How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 18.8 | 1051.7 | 1266.6 | 2332 | 112.4 | 0.050 | 1373.6 | 9.85 | N/—/0 | 0.0000 | Thank you, Alex. The household is aware of your delivery. Please go ahead and leave the parcel by the door. Have a great day! |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 506.5 | 599.2 | 1497 | 47.6 | 0.032 | 646.9 | 2.17 | —/—/0 | 0.0000 | Enjoy the rest of your day! |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 88.7 | 154.5 | 2478 | 46.1 | 0.031 | 200.6 | 2.02 | —/—/0 | 0.0000 | Have a wonderful evening! |
| `fast_amazon_drop.turn1` | 26.0 | 604.2 | 849.5 | 2273 | 99.3 | 0.040 | 974.7 | 4.47 | N/—/0 | 0.0000 | Thank you for leaving the package by the door. Have a great day! |
| `solicitor_solar.turn1` | 26.4 | 147.7 | 275.2 | 2160 | 122.3 | 0.041 | 423.7 | 6.92 | —/—/0 | 0.0000 | I'm sorry, but we're not interested in solar estimates at this time. Have a great day! |
| `spanish_amazon_drop.turn1` | 0.0 | 0.0 | 0.0 | — | — | — | — | 0.00 | —/—/0 | — | ERR: HTTPStatusError: Client error '400 Bad Request' for url 'http://127.0.0.1:13320/v1/audio/speech' For more information ch |
| `urgent_water.turn1` | 28.9 | 754.5 | 968.6 | 2285 | 115.5 | 0.048 | 1112.7 | 4.90 | N/—/0 | 0.0000 | Thank you for letting us know. We’re alerting the household right away. |

### `gemma4-cascaded-qwen3-asr+qwen3-tts-base-q4` (Tier 2)
Stack `loom-gemma4-cascaded-qwen3-asr` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `qwen3-asr-1.7b` · audio_in=`False` · vision=`True` · E2E p50=`1005.5 ms` · p95=`1531.0 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 1257.0 | 1431.8 | 0 | 252.4 | 0.311 | 1683.3 | 4.10 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who is visiting and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 325.7 | 257.5 | 369.6 | 1394 | 284.2 | 0.305 | 979.3 | 3.04 | —/—/0 | 0.0000 | Good afternoon! How can I assist you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 624.6 | 57.8 | 125.2 | 1667 | 255.9 | 0.432 | 1005.5 | 3.44 | N/—/0 | 0.0000 | Got it, thank you. I'll let the occupants know right away. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 65.4 | 207.9 | 1736 | 137.6 | 0.277 | 345.5 | 2.62 | —/—/0 | 0.0000 | Take your time while we let them know. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 64.9 | 277.7 | 1780 | 135.2 | 0.245 | 412.9 | 2.42 | —/—/0 | 0.0000 | Have a wonderful rest of your Saturday. |
| `fast_amazon_drop.turn1` | 553.5 | 58.5 | 126.7 | 1621 | 257.4 | 0.347 | 937.3 | 5.16 | N/E/0 | 0.0000 | Got it, thank you. I'll have the driver leave it right by the door for you. Have a good evening. |
| `solicitor_solar.turn1` | 612.7 | 58.7 | 301.6 | 1621 | 227.6 | 0.268 | 1141.7 | 4.42 | —/E/0 | 0.0000 | I'm sorry, but I'm not able to help with that today. |
| `spanish_amazon_drop.turn1` | 442.3 | 58.0 | 194.5 | 1621 | 623.9 | 0.291 | 1260.5 | 8.04 | N/E/0 | 0.0000 | Hola, gracias por traer el paquete. Por favor, déjelo cerca de la puerta y que tenga un buen día. |
| `urgent_water.turn1` | 741.4 | 57.7 | 301.4 | 1621 | 259.9 | 0.324 | 1302.6 | 4.62 | N/—/0 | 0.0000 | Oh my, a burst pipe? I'll let the occupants know right away. |

### `gemma4-cascaded-moonshine+qwen3-tts-base-q4` (Tier 2)
Stack `loom-gemma4-cascaded-moonshine` · LLM `google/gemma-4-E4B-it` · TTS `Qwen/Qwen3-TTS-12Hz-1.7B` (`reference`) · STT `moonshine-streaming-tiny` · audio_in=`False` · vision=`True` · E2E p50=`1536.0 ms` · p95=`3201.5 ms` · errs=`0`

| Scenario / Turn | STT ms | LLM TTFT ms | LLM Total ms | KV Tok | TTS TTFB ms | TTS RTF | E2E 1st Audio ms | Dur s | Notify / End / Leaks | RT WER | Reply / Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `multiturn_fedex_sig.turn0_greeting` | 0.0 | 672.2 | 849.5 | 0 | 264.8 | 0.296 | 1114.1 | 4.32 | —/—/0 | 0.0000 | It's a lovely evening out. Can I ask who I'm speaking with and how I can help? |
| `multiturn_fedex_sig.turn1_vague_greeting` | 631.0 | 43.9 | 110.6 | 1644 | 169.0 | 0.284 | 910.4 | 2.98 | —/—/0 | 0.0000 | Good afternoon. How can I help you today? |
| `multiturn_fedex_sig.turn2_fedex_sig` | 1881.4 | 57.8 | 125.9 | 1670 | 255.8 | 0.743 | 2262.9 | 1.02 | N/E/0 | 0.0000 | Got it, thank you. |
| `multiturn_fedex_sig.turn3_standby_checkin` | 0.0 | 67.0 | 244.6 | 1731 | 141.5 | 0.302 | 386.0 | 1.14 | —/—/0 | 0.0000 | I'll let them know. |
| `multiturn_fedex_sig.turn4_timeout_goodbye` | 0.0 | 66.4 | 247.8 | 1773 | 138.8 | 0.246 | 386.6 | 2.14 | —/—/0 | 0.0000 | Have a wonderful rest of your day. |
| `fast_amazon_drop.turn1` | 1493.5 | 62.0 | 203.7 | 1621 | 260.9 | 0.354 | 1957.9 | 4.06 | N/E/0 | 0.0000 | "Thank you so much! Please feel free to head on your way." |
| `solicitor_solar.turn1` | 1862.6 | 57.5 | 166.0 | 1621 | 513.6 | 0.308 | 2541.9 | 4.70 | —/E/0 | 0.0000 | I appreciate the offer, but we are not interested in solar estimates today. |
| `spanish_amazon_drop.turn1` | 939.5 | 0.0 | 0.1 | — | — | — | — | 0.00 | —/—/0 | — |  |
| `urgent_water.turn1` | 3003.8 | 58.6 | 297.6 | 1621 | 255.5 | 0.361 | 3556.7 | 4.62 | N/—/0 | 0.0000 | Oh my, a burst pipe? I'll let the occupants know right away. |

## 6. Honest Gaps, Observed Errors & Unavailable Models

### Observed Errors in This Run
- **`kokoro-82m` on `spanish_amazon_drop.turn1` (both Gemma-4 and Qwen3-Omni configs):** HTTP 400 from `/v1/audio/speech` — Kokoro-v1.0-US is English-only and rejects accented Spanish text. All 8 English turns per config completed with `WER 0.0` and `RTF 0.044–0.054`.
- **`qwen3-omni-cascaded-granite` on Suite 4 `spanish_amazon_drop` (`noisy3db`):** 1 HTTP 400 from `/v1/chat/completions` (other 19 cases succeeded).
- **`gemma4-cascaded-moonshine` on Suite 4 `greeting_only` (`noisy3db`):** HTTP 400 `INVALID_ARGUMENT` (`transcription_request_error`) from `/v1/audio/transcriptions` on Moonshine.
- **`qwen3-omni-audio` `end_session` recall:** While notify recall/precision was `10/10` clean and `10/10` noisy-3dB, `end_session` was only `3/8` clean and `4/8` noisy-3dB (far lower than `gemma4-cascaded-granite` `8/8` / `8/8`).
- **`qwen3-tts-custom-q4` p95 TTFB spike:** Microbench showed `78.2 ms` p50 but `504.1 ms` p95 (likely cold-shape compile or prompt length variance with style instructions).
- **`OccupantNotification.urgent` schema omission:** `home-voice-agent`'s `OccupantNotification` dataclass lacks an `.urgent` field, so urgent-flag passthrough could not be credited in Suite 4 (notify recall on `urgent_water` was measured accurately).

### Models Unavailable on `halo-1` or Not HTTP-Wired
- **`qwen3-tts` `0.6b` variants (`custom-0.6b`, `base-0.6b`, `*-0.6b-q8`):** Weights exist in HF cache, but `parameter_06b/` in `qwen3-tts-cowboy` is not populated; excluded from active serving matrix.
- **`higurashi-ai/Haru-4B` (`loom-haru4b-duplex`, Path 2A):** Missing `parameter/model.safetensors` & `config.json` on `halo-1` (moved to `halo-2`).
- **`fish-drama3`:** No model card or weights on `halo-1` (moved to `halo-2`).
- **`qwen3-omni` Config B+ (`TAP2` zero-copy Thinker→Talker):** Implemented on local `hrx-system` branch `feat/wave6-hrx-tap24-prefix-runner` (`tap_bridge_runner`), not yet wired into HTTP `loom-serve-unified`.

## 7. Recommendations by Use Case

| Use Case | Recommended Stack | Why |
| --- | --- | --- |
| **Best overall reliability & decision quality (Outdoor Doorbell)** | `loom-gemma4-cascaded` (`gemma4-cascaded+qwen3-tts-base-q4`) | **Perfect `10/10N 8/8E` clean & `10/10N 8/8E` noisy-3dB**, `guard=PASS`, `0` leaks, `667.6 ms` E2E p50, `WER 0.0069`, Spanish OK, low GTT (`sidecars`). |
| **Fastest all-round multilingual E2E (Live prod unified)** | `loom-gemma4-audio-omni-speech` (`gemma4-audio+qwen3-omni-speech-aiden`) | **`532.0 ms` E2E p50**, `RTF 0.270`, `WER 0.0`, `0` errs, vision + audio-native + Spanish OK. |
| **Fastest English-only E2E** | `loom-gemma4-audio-kokoro` (`gemma4-audio+kokoro-82m`) | **`488.6 ms` E2E p50**, **`RTF 0.054`** (microbench `0.017`), `WER 0.0` on English — do **not** use where Spanish replies can occur. |
| **Fastest LLM brain w/ strong Suite 4 (no vision needed)** | `loom-qwen4-35b-cascaded` | **`513.9 ms` E2E p50**, `82.4 ms` TTFT p50, `10/10N` clean (`guard=PASS`, `0` leaks), text-only (vision disabled). |
| **Best Qwen3-Omni-30B-A3B config** | `loom-qwen3-omni-speech` (`chelsie` or `aiden`) | `671.5–672.1 ms` E2E p50, **`140.8–159.8 ms` TTS TTFB**, **`RTF 0.237–0.247`**, `10/10N` clean & noisy; needs prompt/policy tuning for `end_session` (`3–4/8`). |
| **Best expressive style-controlled TTS** | `loom-gemma4-audio-tts-custom-q4` | Free-text `instructions`, `WER 0.0`, `727.9 ms` E2E p50 (watch `504 ms` microbench p95). |
| **Best Q8 cloned-voice fidelity** | `loom-gemma4-audio-tts-base-q8` | `597.7 ms` E2E p50, `WER 0.0`, `RTF 0.393` (vs `0.295` on `base-q4-c16-p4`). |
| **Do not use for production STT** | `qwen3-asr-1.7b`, `moonshine-streaming-tiny` | Granite CTC (`16.9 ms`, `0.000–0.028` WER) is **31× faster** than Qwen3-ASR (`531.8 ms`, `0.122` WER) and **83× faster** than Moonshine (`1408.8 ms`, `0.141–0.150` WER). |

