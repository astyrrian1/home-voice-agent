# Home Voice Agent

Full-duplex, 100% local front-door voice concierge targeting **AMD Strix Halo (`gfx1151`)** and **HRX Loom (`loom-serve`)** via OpenAI-compatible HTTP endpoints (with optional **ROCm** and generic **OpenAI-compatible** backends), integrated directly with **`go2rtc`**, **Home Assistant**, and **Frigate**.

Zero cloud AI SDKs, zero external speech APIs, and zero lock/alarm/access-control exposure to the porch.

---

## Highlights

- **Swappable Local Inference (`loom`, `loom_omni`, `loom_realtime`, `openai_compat`, `rocm`):** Primary production path runs **AMD HRX Loom** (`granite-speech-5.0-470m-turboctc`, `gemma-4-E4B-it` with `gemma4a` audio + vision + KV-cache checkpoints, and `Qwen3-TTS-12Hz-1.7B` / optional `Kokoro-82M`). Select a full preset via `STACK_PROFILE`, or set `INFERENCE_BACKEND=openai_compat` with `STT_URL` / `LLM_URL` / `TTS_URL` to run against any OpenAI-compatible local servers (Ollama, vLLM, llama.cpp, Speaches, Kokoro-FastAPI) without a Loom lockfile. Fails closed (`/readyz` HTTP `503`) unless the active inference backend and native AEC worker are live.
- **Full-Duplex WebRTC Audio & Barge-In:** Outbound local-LAN WebRTC (`/api/webrtc` `PCMU/8000` speaker `#backchannel=1` + on-demand WebRTC Opus or in-process `PyAV` mic decode—zero `ffmpeg` subprocesses and zero reverse HTTP pulls). Paired with a 10 ms C++17 WebRTC AudioProcessing worker (AEC + high-pass filter + noise suppression + stateful 45-tap polyphase `2/3` anti-alias decimator) and local CPU Silero VAD v5 wind gating so visitors can interrupt mid-sentence without echo loops.
- **Unified Agent-Orchestrated Loop:** One multimodal tool-calling loop handles visitor speech, 6 s silence heartbeats, porch-empty events, and owner quick-actions via externalized prompts in [`prompts/`](prompts/). The agent decides dynamically when to speak, call `notify_occupants`, call `end_session`, or call `stay_silent` (which rolls back the KV checkpoint cleanly with zero context bloat).
- **Decoupled Home Automation, Media Transport & OpenAPI 3.1 Ingress:** Every external dependency is a setting of your choosing (`INFERENCE_BACKEND`, `HOME_PLATFORM`, `MEDIA_TRANSPORT`, `FRIGATE_MQTT_HOST`, `ONVIF_ENABLED`). Run with **Home Assistant + `go2rtc` + Frigate**, or completely **standalone** (`HOME_PLATFORM=standalone`, `MEDIA_TRANSPORT=rtsp_direct` or `null`, `FRIGATE_MQTT_HOST=""`, `INFERENCE_BACKEND=openai_compat`) using [`zones.standalone.example.yaml`](zones.standalone.example.yaml) and the OpenAPI `/v1/events/*` HTTP API (`/docs`, `/openapi.json`).

## Pluggable Adapter Settings

Swap any external integration independently via environment variables or `$VOICE_AGENT_OVERLAY_DIR/profile.yaml`:

| Subsystem | Setting | Options | Notes |
| --- | --- | --- | --- |
| **Stack profile** | `STACK_PROFILE` | `loom-gemma4-audio` \| `loom-gemma4-cascaded` \| `loom-qwen3-omni-hybrid` \| `loom-qwen3-omni-native` \| `loom-haru4b-duplex` \| `rocm-reference` \| `openai-compat` | Selects a curated preset under [`stacks/`](stacks/). |
| **Inference** | `INFERENCE_BACKEND` | `loom` \| `loom_omni` \| `loom_realtime` \| `openai_compat` \| `rocm` | `openai_compat` targets any OpenAI-compatible `STT_URL` / `LLM_URL` / `TTS_URL`. |
| **Home platform** | `HOME_PLATFORM` | `homeassistant` \| `standalone` \| `webhook` | `standalone`/`webhook` track door/enable state in memory and optionally POST JSON to `WEBHOOK_URL`. |
| **Media transport** | `MEDIA_TRANSPORT` | `go2rtc` \| `rtsp_direct` \| `null` | `rtsp_direct` uses direct PyAV `AUDIO_INPUT_URL`, HTTP(S) `SNAPSHOT_URL`, and optional WAV POST `MEDIA_TALK_WEBHOOK_URL`. Can also be set per zone in `zones.yaml`. |
| **Event ingress** | `FRIGATE_MQTT_HOST` | host or `""` | Leave empty to disable Frigate MQTT and drive events via `POST /v1/events/*`. |
| **Doorbell button** | `ONVIF_ENABLED` | `false` \| `true` | Optional ONVIF PullPoint button listener. |

---

## Measured Turn-by-Turn Latency (AMD Strix Halo `gfx1151`)

Verified live on a unified single-KFD `loom-serve` instance (`maximum_queue_count=1`, `20`-clip clean + `+3 dB` noisy doorbell corpus with `porch_800x600.jpg` vision prefill and live tool calling, post-PR #1 `1d07e6f`):

| Stack Profile | Accuracy (Clean / Noisy) | E2E TTFA p50 (excl. VAD) | E2E TTFA p50 (`+470 ms` VAD) | Clean Notify p50 | STT p50 | Round-Trip WER | Notes |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | --- |
| **`loom-gemma4-audio`** *(prod default)* | `10/10 N, 9/9 E` (both) · `0` leaks | **`492.9 ms`** (`538.0` clean / **`469.4`** noisy) | **`962.9 ms`** (`939.4` noisy) | **`731.2 ms`** | `18.8–23.1 ms` *(async)* | **`0.0308`** | Native `gemma4a` audio + vision, non-blocking Granite audit, tool-call TTS flush (`4.2–4.8× RT` Qwen3-TTS-1.7B) |
| **`loom-gemma4-cascaded`** | `10/10 N, 9/9 E` (both) · `0` leaks | **`464.6 ms`** (`450.4` clean / **`453.4`** noisy) | **`920.4 ms`** clean | `806.9 ms` | `18.5 ms` *(serial)* | **`0.0000`** | Tightest clean-speech consistency (`DRIFT_STEER 2/2`, `0` fallback claims) |
| *Reference: `Kokoro-82M` (`END_SILENCE_MS=320`)* | — | *`~260–390 ms` post-VAD* | *`~580–710 ms`* | — | *`24–28 ms`* | — | Ultra-fast non-expressive BF16 TTS (`31–34× RT`, `39–57 ms` warm KV TTFT) |

See the canonical **[Benchmarks & Voice-Stack Leaderboard](docs/benchmarks/README.md)** (enforced by [`docs/benchmarks/STANDARD.md`](docs/benchmarks/STANDARD.md) and `make bench-check`) for the controlled apples-to-apples 17-config E2E evaluation ([`all-configs-e2e-eval.md`](docs/benchmarks/all-configs-e2e-eval.md)), the 48-scenario Corpus v2 stress/security report ([`corpus-v2-eval.md`](docs/benchmarks/corpus-v2-eval.md)), audio-native & cascaded stage-by-stage waterfalls, and all historical studies — including [`docs/benchmarks/tts-and-turn-by-turn-qwen3-vs-kokoro.md`](docs/benchmarks/tts-and-turn-by-turn-qwen3-vs-kokoro.md), [`docs/benchmarks/e2e-loom-vs-legacy-power-modes.md`](docs/benchmarks/e2e-loom-vs-legacy-power-modes.md), and [`docs/next-generation-speech-roadmap.md`](docs/next-generation-speech-roadmap.md) (`Qwen3-Omni` / `Haru-4B` status). For repository invariants and agent workflow skills, see [`AGENTS.md`](AGENTS.md) and [`.agents/skills/`](.agents/skills/).

---

## Architecture Overview

```mermaid
flowchart LR
  Cam["Doorbell Camera<br/>(RTSP + Two-Way Talk)"] <--> Go2["go2rtc<br/>(/api/webrtc + /api/frame.jpeg)"]
  Frigate["Frigate MQTT<br/>(frigate/events)"] --> Agent["home-voice-agent<br/>(:8189 loopback)"]
  Go2 <-->|"PCMU/8000 RTP out<br/>Opus / PyAV 16kHz in"| Agent
  Agent <-->|"JSONL stdio<br/>10ms frames"| AEC["C++17 WebRTC APM<br/>(AEC + NS + 2/3 FIR)"]
  Agent <-->|"127.0.0.1:13320 / :13321 / :13323"| Loom["AMD HRX Loom<br/>(Granite STT + Gemma-4 VLM + Kokoro/Qwen3 TTS)"]
  Agent <-->|"/api/websocket + REST"| HA["Home Assistant<br/>(Mobile Push + Local Indoor TTS)"]
```

See [`docs/architecture.md`](docs/architecture.md) for the full audio pipeline, barge-in state machine, and security boundaries.

---

## Quickstart (Local Development on macOS or Linux)

`home-voice-agent` uses [`uv`](https://docs.astral.sh/uv/) and Python **3.12+**. For local development on macOS or machines without `libwebrtc-audio-processing-dev`, [`scripts/dev_aec_worker.py`](scripts/dev_aec_worker.py) speaks the exact same JSONL protocol and polyphase resampler as the C++ worker.

```bash
# 1. Create .venv (Python 3.12) and install locked runtime + dev dependencies
make sync

# 2. Run ruff lint, format check, repo-wide mypy, prompt/lock validation, and all tests
make check

# 3. Run the deterministic full-duplex echo, wind-gust, and barge-in lab
make voice-lab

# 4. Run the multi-turn end-to-end doorbell voice-concierge benchmark (dry-run or live)
make e2e-bench
```

To run the server locally in fail-closed passive mode (`PASSIVE_MODE=true`, no external HA/MQTT side effects):

```bash
cp .env.example .env
AEC_WORKER_COMMAND="python3 scripts/dev_aec_worker.py --engine native_webrtc_apm --stream-delay-ms {stream_delay_ms}" \
  uv run home-voice-agent
```

On Debian Trixie+ / Ubuntu 24.10+ with `libwebrtc-audio-processing-dev` (`>= 1.0`, `webrtc-audio-processing-1`) and `nlohmann-json3-dev` installed, compile and smoke-test the native C++17 worker directly:

```bash
make build-native
```

---

## Production Deployment (Docker/Podman Compose or Podman Quadlet)

For a fast container launch on Linux with Docker Compose or Podman Compose, copy [`compose.example.yaml`](compose.example.yaml) and `.env.example`:

```bash
cp .env.example .env
cp compose.example.yaml compose.yaml
docker compose up -d --build
curl -fsS http://127.0.0.1:8189/readyz
```

See [`docs/deployment.md`](docs/deployment.md) for the complete step-by-step operator guide covering:

1. Required `go2rtc` `#backchannel=1` and on-demand `#audio=opus` stream configuration.
2. Companion `loom-serve` endpoints (`127.0.0.1:13320` speech, `127.0.0.1:13321` multimodal LLM, optional `127.0.0.1:13323` `kokoro-tts-loom`).
3. Building `localhost/home-voice-agent:0.1.0` from [`Containerfile`](Containerfile).
4. Configuring `~/.config/home-voice-agent/agent.env` (`chmod 600`) and personal prompt fragments in `~/.config/home-voice-agent/prompts/` (`chmod 644`).
5. Starting [`quadlet/home-voice-agent.container`](quadlet/home-voice-agent.container) and verifying `/readyz` + `/metrics`.

---

## Customizing Prompts & Private Residence Fragments

All checked-in files under [`prompts/`](prompts/) remain 100% generic:

- [`prompts/concierge_system.md`](prompts/concierge_system.md) — system prompt template (`{door_state}` placeholder).
- [`prompts/vision_prefill.md`](prompts/vision_prefill.md) — untrusted porch snapshot prefill prompt.
- [`prompts/utterances.toml`](prompts/utterances.toml) — default greeting, owner action utterances, tool fallbacks, and `[agent_cues]`.

Put personal or residence-specific details (street address, pronunciation guidance, delivery drop-off spots) in **`prompts/local/`** (copied from [`prompts/local.example/`](prompts/local.example/)), which is gitignored and dockerignored:

- `prompts/local/*.md` — sorted Markdown fragments appended to the system prompt at runtime.
- `prompts/local/utterances.toml` — optional overrides for `[concierge]`, `[owner_actions]`, or `[agent_cues]`.

---

## HTTP Endpoints & Home Assistant Controls

By default the server binds to **`127.0.0.1:8189`**:

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/healthz` | `GET` | Liveness probe (`200 OK`, reports `passive_mode`). |
| `/readyz` | `GET` | Fail-closed readiness probe (`200 OK` only when the active inference backend and native 10 ms WebRTC APM worker pass verification; `503` otherwise). |
| `/metrics` | `GET` | Prometheus `0.0.4` gauges, counters, and STT / TTFT / first-audio latency histograms. |
| `/docs`, `/openapi.json` | `GET` | Interactive Swagger UI and OpenAPI 3.1 schema for all HTTP endpoints. |
| `/v1/events/ring` | `POST` | Trigger a doorbell ring from any automation, NVR, or script (requires `Bearer $EVENT_API_TOKEN` when configured, otherwise loopback-only). |
| `/v1/events/person` | `POST` | Deliver generic `detected` / `departed` person events without requiring Frigate MQTT. |
| `/v1/events/door` | `POST` | Report door `opened` / `closed` transitions (cancels active session on open, arms cooldown). |
| `/v1/events/owner-action` | `POST` | Submit owner quick-actions (`WAIT`, `ASK_REASON`, `LEAVE`, `STOP`, `REPLY`) from external apps or webhooks. |
| `/v1/context`, `/v1/context/{key}` | `GET`, `PUT`, `DELETE` | Manage keyed, TTL-expiring runtime context notes injected into `<trusted_environment_context>`. |
| `/v1/debug/session` | `GET` | Loopback-only (`127.0.0.1` / `::1`) live session & AEC telemetry snapshot. |
| `/v1/debug/ring` | `POST` | Loopback-only synthetic button trigger for testing. |
| `/v1/debug/stop` | `POST` | Loopback-only active session stop. |

### Actionable Mobile Notification Events

When a session starts or `notify_occupants` fires, Home Assistant receives a tagged mobile notification (`doorbell_ai_<session_id>`) supporting:

- `DOORBELL_AI_REPLY` — speak your typed custom reply aloud to the visitor and stream live `Visitor:` / `Agent:` / `You:` transcript updates back to the notification.
- `DOORBELL_AI_WAIT` — tell the visitor someone will be right with them.
- `DOORBELL_AI_ASK_REASON` — ask the visitor what brings them by.
- `DOORBELL_AI_LEAVE` — politely decline and end the session once spoken.
- `DOORBELL_AI_STOP` — end the active session immediately.

---

## Project Structure

```text
home-voice-agent/
├── assets/
│   └── silero_vad_v5.onnx           # SHA-256 verified Silero VAD v5 ONNX weights (MIT)
├── docs/
│   ├── architecture.md              # Audio pipeline, barge-in, KV reuse & security design
│   ├── benchmarks/                  # Canonical leaderboard (README.md), STANDARD.md & reports
│   ├── deployment.md                # Halo AI Quadlet, go2rtc, HA & Frigate setup guide
│   └── next-generation-speech-roadmap.md # Strix Halo + Loom speech model viability & rollout plan
├── compose.example.yaml             # 5-minute Docker/Podman Compose quickstart
├── locks/
│   └── loom-models.json             # Pinned HRX Loom STT, VLM, and TTS model lockfile
├── native/
│   └── doorbell_webrtc_apm_worker.cc # C++17 10 ms WebRTC APM AEC + NS + 2/3 FIR worker
├── nftables/
│   └── voice-agent.nft              # Optional host firewall ruleset for port 8189
├── prompts/                         # Generic system/vision prompts & utterances.toml
├── quadlet/
│   └── home-voice-agent.container   # Hardened rootless Podman Quadlet unit
├── scripts/
│   ├── calibrate_aec_delay.py       # Loopback ERLE sweep for AEC_STREAM_DELAY_MS
│   ├── dev_aec_worker.py            # Pure-Python dev/test mirror of the C++ AEC worker
│   ├── run_e2e_doorbell_bench.py    # Multi-turn E2E doorbell benchmark (Loom vs. Legacy)
│   └── run_voice_bench.py           # 20-prompt conversational benchmark runner
├── src/home_voice_agent/
│   ├── __init__.py                  # Package version metadata
│   ├── aec.py                       # Async JSONL client & WarmAecWorkerPool
│   ├── barge_in.py                  # Full-duplex VAD, echo-envelope gate & turn commit
│   ├── cli.py                       # `home-voice-agent` console entry point
│   ├── dsp.py                       # Wake dither, soft limiter & PCM chunk helpers
│   ├── go2rtc_bridge.py             # Outbound go2rtc WebRTC + snapshot + PyAV bridge
│   ├── ha_ws.py                     # Persistent HA WebSocket trigger client & notifier
│   ├── healthcheck.py               # Container healthcheck probe
│   ├── loom_engine.py               # Async HRX Loom STT, VLM+tools & streaming PCM TTS
│   ├── loom_lock.py                 # Lockfile loader & /v1/models provenance verifier
│   ├── loom_text.py                 # Control-token/tool parsers & indoor TTS sanitizer
│   ├── main.py                      # FastAPI lifespan & HTTP endpoints
│   ├── metrics.py                   # Prometheus metrics & histograms
│   ├── orchestrator.py              # Single-owner session lifecycle coordinator
│   ├── ports.py                     # Thin typing.Protocol seams (HomePlatform, MediaTransport, VoiceEngine)
│   ├── prompts.py                   # Externalized prompt/utterance catalog loader
│   ├── settings.py                  # Typed Pydantic v2 environment configuration
│   ├── speaker_queue.py             # Real-time 20 ms speaker pacing & generation flush
│   ├── standalone_platform.py       # Zero-HA in-memory platform + optional JSON webhook sink
│   ├── triggers.py                  # Generic + Frigate MQTT person filter & ONVIF button watcher
│   ├── vad.py                       # Local CPU Silero VAD v5 ONNX gate
│   └── webrtc_transport.py          # Outbound aiortc /api/webrtc & PyAV RTSP transport
├── systemd/                         # Companion Loom LLM & firewall systemd units
├── tests/                           # Offline unit, integration & full-duplex audio lab suites
├── Containerfile
├── CONTRIBUTING.md
├── LICENSE
├── Makefile
├── SECURITY.md
├── SPEC.md
└── pyproject.toml
```

---

## Contributing & License

Contributions are welcome—see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
Licensed under the [MIT License](LICENSE).
