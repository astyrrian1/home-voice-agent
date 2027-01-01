# Spec: `home-voice-agent` — V1 (Full-Duplex Halo AI + Native Loom)

## Objective
Provide a 100% local, zero-cloud, full-duplex front-doorbell voice concierge running on **Halo AI** as a rootless Podman Quadlet. The default backend targets **AMD HRX Loom (`loom-serve`)** over local OpenAI-compatible HTTP endpoints (with optional `INFERENCE_BACKEND=rocm` and `INFERENCE_BACKEND=openai_compat` backends):

- **STT:** `ibm-granite/granite-speech-5.0-470m-turboctc` on Loom (`18.5–23.1 ms` p50 live on `127.0.0.1:13320`; runs as a non-blocking background audit on `loom-gemma4-audio` and serial input on `loom-gemma4-cascaded`).
- **Multimodal Vision + Audio + Chat LLM:** `google/gemma-4-E4B-it` on Loom (`127.0.0.1:13321`, `gemma4a` native audio encoder, `vision_encoder.loom`, `AtomicChat` Q8_0 speculative drafter `draft_depth=3`, and `X-Loom-Session` KV prefix reuse; `98.28 tok/s` isolated decode vs `57.07 tok/s` undrafted `llamacpp-rocm/b1424`).
- **TTS:** `Qwen/Qwen3-TTS-12Hz-1.7B` (`base-q4-c16-p4`, `4.2–4.8× RT`, `24 kHz` PCM16 on `127.0.0.1:13320`) in the live unified production stack, with optional `hexgrad/Kokoro-82M` on `kokoro-tts-loom` (`127.0.0.1:13323`, `31–58× RT`) or `Qwen/Qwen3-TTS-12Hz-0.6B`; a startup-cached opening greeting plays immediately while the porch camera snapshot and HA environment context prefill in parallel.
- **Unified Agent-Orchestrated Loop:** One Gemma 4 tool-calling loop (`notify_occupants`, `end_session`, `stay_silent` with KV-cache rollback) handles visitor speech, 6 s silence heartbeats, porch-empty events (with 20 s hard failsafe), and owner quick-actions.
- **Full-Duplex Audio & Barge-In:** Outbound local-LAN `go2rtc` WebRTC (`/api/webrtc` `PCMU/8000` speaker `#backchannel=1` + on-demand WebRTC Opus or in-process `PyAV` 16 kHz mic decode, zero `ffmpeg` subprocesses and zero reverse HTTP callbacks) processed through a persistent warm C++17 `doorbell-webrtc-apm-worker` (`10 ms` WebRTC AEC + `kHigh` noise suppression + stateful 45-tap polyphase `2/3` FIR anti-alias resampler), local CPU Silero VAD v5 wind gating, single acoustic `END_SILENCE_MS` turn commit, `generation_id` mid-sentence stream cancellation, and `300 ms` visitor pre-roll retention.
- **Direct Home Assistant WebSocket:** Single persistent `/api/websocket` `subscribe_trigger` connection to Home Assistant, grouped mobile push notifications (`_snap` full-width camera image + expandable `BigTextStyle` live rolling transcript with inline `REPLY`), and strictly local indoor announcements via `house_communications.speak` (`["tts.halo_piper_lessac", "tts.halo_qwen3_aiden"]`).

## Tech Stack
- Python 3.12+, FastAPI, Pydantic v2 (`extra="forbid"`), `aiortc`, `av` (`PyAV`), `numpy`, `onnxruntime`, `httpx`, `websockets`, `paho-mqtt`, `onvif-zeep`
- C++17 `native/doorbell_webrtc_apm_worker.cc` (`libwebrtc-audio-processing-1`, `nlohmann-json3`)
- AMD HRX Loom (`hrx-loom` / `loom-serve` on `127.0.0.1:13320` and `127.0.0.1:13321`)
- Rootless Podman Quadlet (`quadlet/home-voice-agent.container`)

## Commands
```bash
Sync Env:     make sync
Quality Gate: make check
Auto-Format:  make format
Native Build: make build-native
Audio Lab:    make voice-lab
Benchmark:    make voice-bench
AEC Sweep:    make calibrate-aec-delay
Dev Server:   uv run home-voice-agent
```

## Module Map
```text
locks/loom-models.json                -> Pinned Loom STT, VLM, and TTS model slots & benchmark receipts
assets/silero_vad_v5.onnx             -> SHA-256 verified Silero VAD v5 ONNX weights
native/doorbell_webrtc_apm_worker.cc  -> C++17 10 ms WebRTC AEC + NS + 45-tap polyphase 2/3 FIR worker
prompts/                              -> Generic system/vision prompts & utterances.toml ([agent_cues])
src/home_voice_agent/
  aec.py                              -> Async JSONL WebRTC APM worker client & WarmAecWorkerPool
  barge_in.py                         -> Full-duplex VAD, render-envelope echo gate & END_SILENCE_MS commit
  cli.py                              -> Console entry point (`home-voice-agent`)
  dsp.py                              -> -59 dBFS squelch wake dither, soft limiter & PCM helpers
  go2rtc_bridge.py                    -> Outbound go2rtc WebRTC backchannel, JPEG snapshot & mic reader
  ha_ws.py                            -> Persistent HA WebSocket subscribe_trigger client & bounded notifier
  healthcheck.py                      -> Quote-free container /healthz probe
  loom_engine.py                      -> Loom STT, VLM+tools 2-step loop, KV session prefill & streaming TTS
  loom_lock.py                        -> Fail-closed Loom lockfile loader & live /v1/models verifier
  loom_text.py                        -> Tool-call extractors, early clause splitter & indoor wake-word sanitizer
  main.py                             -> FastAPI lifespan (/healthz, /readyz, /metrics, loopback /v1/debug/*)
  metrics.py                          -> Prometheus 0.0.4 counters, gauges & latency histograms
  orchestrator.py                     -> Single-owner session coordinator & <=2.0s door-open teardown
  prompts.py                          -> Prompt/utterance catalog loader & local fragment merger
  settings.py                         -> Typed environment settings (PASSIVE_MODE=true, LISTEN_HOST=127.0.0.1)
  speaker_queue.py                    -> 20 ms real-time paced speaker queue, AEC render lead & generation flush
  triggers.py                         -> Frigate MQTT person dwell/departure filter & ONVIF button watcher
  vad.py                              -> Local CPU Silero VAD v5 ONNX probability gate
  webrtc_transport.py                 -> Outbound aiortc /api/webrtc peer & in-process PyAV RTSP decoder
```

## Invariants & Boundaries
- **Fail-closed local provenance:** `/readyz` returns HTTP `503` unless every slot in `locks/loom-models.json` reports `loom` runtime readiness and the 10 ms native WebRTC APM worker passes a render/capture probe.
- **Zero cloud or private LAN leaks:** Checked-in files must never import cloud AI SDKs or embed private LAN IPs (`192.168.x.x`), personal names, street addresses, or credentials (enforced by `tests/test_packaging_invariants.py`).
- **Physical-entry safety:** Never expose lock, alarm, garage, or access-control tools to doorbell conversations; sanitize indoor TTS announcements against smart-speaker wake phrases; release mic and speaker within `<= 2.0s` when the door opens or the HA AI toggle turns off.
