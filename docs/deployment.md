# Deployment Guide (Halo AI + Podman Quadlet)

This guide walks through deploying `home-voice-agent` on an AMD Strix Halo host alongside **HRX Loom (`loom-serve`)**, **`go2rtc`**, **Home Assistant**, and **Frigate**.

*(All example IP addresses below use RFC 5737 `192.0.2.x` placeholders—substitute your own LAN addresses in `~/.config/home-voice-agent/agent.env`.)*

---

## 1. Prerequisites

### A. Local Inference Backend (`INFERENCE_BACKEND=loom`, `openai_compat`, or `rocm`)

#### Primary Backend: HRX Loom (`INFERENCE_BACKEND=loom`, default)
The agent verifies three pinned model slots matching [`locks/loom-models.json`](../locks/loom-models.json):
- **`127.0.0.1:13320`** (`LOOM_SPEECH_URL`, see [`systemd/halo-loom-serve.service`](../systemd/halo-loom-serve.service), tuned with `--device=amdgpu://0?completion_spin_ns=2000000`):
  - `ibm-granite/granite-speech-5.0-470m-turboctc` (`recognition`)
  - `Qwen/Qwen3-TTS-12Hz-1.7B` (`speech`, recommended preset **`base-q4-c16-p4`** — Q4 Talker + FP16 Code2Wav + Q4 Code Predictor 5L; or `Qwen/Qwen3-TTS-12Hz-0.6B`)
- **`127.0.0.1:13321`** (`LOOM_LLM_URL`, see [`systemd/halo-loom-llm.service`](../systemd/halo-loom-llm.service), tuned with `--device=amdgpu://0?completion_spin_ns=1000000` and `--workers=8`):
  - `google/gemma-4-E4B-it` (`text` + vision encoder; optional native audio via `gemma-4-E4B-it-audio` + `hrx-system` `feat/text-input-audio` with `LOOM_AUDIO_INPUT_ENABLED=true` and `LOOM_AUDIO_TRIM_SILENCE=true`)
- *(Optional, recommended for lowest latency)* **`127.0.0.1:13323`** (`LOOM_TTS_URL` running `kokoro-tts-loom`):
  - `hexgrad/Kokoro-82M` (`~89 ms` / `31–34× RT` packed BF16 on `gfx1151`), configurable with `LOOM_TTS_MODEL`, `LOOM_TTS_VOICE`, `LOOM_TTS_SPEED`, and `LOOM_TTS_PRONUNCIATIONS` (JSON map of word → IPA overrides).

#### Generic OpenAI-Compatible Backend (`INFERENCE_BACKEND=openai_compat`)
To run on non-Loom local servers (Ollama, vLLM, llama.cpp, Speaches, Kokoro-FastAPI, etc.) without a Loom lockfile:
- Set `INFERENCE_BACKEND=openai_compat`.
- Configure `STT_URL` + `STT_MODEL`, `LLM_URL` + `LLM_MODEL`, and `TTS_URL` + `TTS_MODEL` + `TTS_VOICE` (plus optional `INFERENCE_API_KEY`).
- `/readyz` verifies HTTP reachability of the configured OpenAI `/v1/models` endpoints instead of requiring `locks/loom-models.json` provenance headers.

#### Benchmark-Only Reference Backend: `llama.cpp` ROCm (`INFERENCE_BACKEND=rocm`)
For end-to-end Loom vs. ROCm benchmarking (`scripts/run_e2e_doorbell_bench.py`) against [`locks/rocm-models.json`](../locks/rocm-models.json):
- **`127.0.0.1:13331`** (`ROCM_LLM_URL`, see [`systemd/halo-rocm-llm.service`](../systemd/halo-rocm-llm.service)):
  - `llama-server` serving `gemma-4-E4B-it-Q4_K_M.gguf` + `mmproj-F16.gguf` + `AtomicChat` Q8_0 speculative drafter (`--spec-draft-n-max 3`, `--ctx-size 16384 --parallel 2`)
- **`127.0.0.1:13330`** (`ROCM_SPEECH_URL`): external OpenAI-compatible ROCm speech server (set `MIOPEN_FIND_MODE=FAST` to avoid MIOpen dynamic-shape `IsEnoughWorkspace` stalls on `gfx1151`).

### B. `go2rtc` Streams (`192.0.2.20:1984`)
Configure a dedicated `#backchannel=1` talk stream for the doorbell speaker so outbound WebRTC `PCMU/8000` audio routes directly to the camera's two-way talk channel without disturbing recording consumers:

```yaml
streams:
  front_doorbell:
    - rtsp://admin:PASSWORD@192.0.2.50:554/h264Preview_01_main
    - ffmpeg:front_doorbell#audio=opus
  front_doorbell_agent_talk:
    - rtsp://admin:PASSWORD@192.0.2.50:554/h264Preview_01_main#backchannel=1
```

### C. Home Platform: Home Assistant (`HOME_PLATFORM=homeassistant`) or Standalone (`HOME_PLATFORM=standalone` / `webhook`)
For **Home Assistant** (default):
- Long-lived access token (`HA_TOKEN`).
- Master enable toggle: `input_boolean.front_door_doorbell_ai_enabled` (`HA_ENABLED_ENTITY`).
- Door contact sensor: `binary_sensor.front_door_contact` (`HA_DOOR_SENSOR_ENTITY`).
- Physical doorbell button sensor: `binary_sensor.front_doorbell_visitor` (`HA_VISITOR_BUTTON_ENTITY`).
- Mobile app notify target: e.g. `notify.mobile_app_primary_phone` (`HA_MOBILE_NOTIFY_SERVICE`).
- *(Optional)* Weather entity (`HA_WEATHER_ENTITY=weather.home`) and local indoor speaker service: defaults to standard `HA_ANNOUNCE_SERVICE=tts.speak` (or set a custom service such as `house_communications.speak`) with `HA_ANNOUNCE_MEDIA_PLAYER=media_player.home_group`; leave `HA_ANNOUNCE_MEDIA_PLAYER` blank to keep indoor speakers silent.

For **Standalone / Zero-HA** mode (`HOME_PLATFORM=standalone` or `HOME_PLATFORM=webhook`):
- No `HA_TOKEN` or Home Assistant connection is required.
- Optionally set `WEBHOOK_URL` (and `WEBHOOK_TOKEN`) to receive JSON POST events (`session_started`, `visitor_summary`, `live_transcript`, `session_ended`, `session_cleared`), and set `FRIGATE_MQTT_HOST=""` if driving events via the OpenAPI `/v1/events/*` endpoints (protected by `EVENT_API_TOKEN` when configured, otherwise loopback-only).

---

## 2. Build the Container Image

On the Halo host:

```bash
podman build -t localhost/home-voice-agent:0.1.0 -f Containerfile .
```

The multi-stage [`Containerfile`](../Containerfile) compiles `native/doorbell_webrtc_apm_worker.cc` against Debian Trixie's `libwebrtc-audio-processing-dev`, smoke-tests the `10 ms` binary during build, and installs the Python package under unprivileged `appuser` (`uid 10001`).

---

## 3. Configure Secrets & Personal Prompts

Create `~/.config/home-voice-agent/` on the Halo host:

```bash
mkdir -p ~/.config/home-voice-agent/prompts
cp .env.example ~/.config/home-voice-agent/agent.env
chmod 600 ~/.config/home-voice-agent/agent.env

# Optional: add residence-specific prompt fragments & custom greeting
cp prompts/local.example/residence.md ~/.config/home-voice-agent/prompts/residence.md
cp prompts/local.example/utterances.toml ~/.config/home-voice-agent/prompts/utterances.toml
# IMPORTANT: container runs as uid 10001 with :ro bind mount, so prompt files must be world-readable
chmod 644 ~/.config/home-voice-agent/prompts/*
```

Edit `~/.config/home-voice-agent/agent.env`:
1. Start with `PASSIVE_MODE=true` while verifying `/readyz`, then set `PASSIVE_MODE=false` once any legacy doorbell agent is stopped.
2. Keep `LISTEN_HOST=127.0.0.1` unless an allowlisted LAN Prometheus scraper needs `:8189/metrics`. If exposing `:8189` beyond loopback, install the nftables policy and system firewall unit first:

```bash
sudo install -d -m 755 /etc/home-voice-agent/nftables
sudo install -m 644 nftables/voice-agent.nft /etc/home-voice-agent/nftables/voice-agent.nft
# Edit /etc/home-voice-agent/nftables/voice-agent.nft to match your allowlisted scraper/bridge IPs
sudo install -m 644 systemd/halo-voice-agent-firewall.service /etc/systemd/system/halo-voice-agent-firewall.service
sudo systemctl daemon-reload
sudo systemctl enable --now halo-voice-agent-firewall.service
```

---

## 4. Install & Start the Podman Quadlet

For a **rootless user Quadlet** (`~/.config/containers/systemd/`):

```bash
mkdir -p ~/.config/containers/systemd
cp quadlet/home-voice-agent.container ~/.config/containers/systemd/
# Note: remove Requires=halo-voice-agent-firewall.service when running under systemd --user
# (user units cannot reference system-scope firewall units; LISTEN_HOST=127.0.0.1 is already loopback-only).
systemctl --user daemon-reload
systemctl --user start home-voice-agent.service
```

---

## 5. Verification & AEC Calibration

```bash
# 1. Fail-closed Loom + native WebRTC APM readiness (expect HTTP 200)
curl -fsS http://127.0.0.1:8189/readyz | python3 -m json.tool

# 2. Inspect live session & HA state hydration
curl -fsS http://127.0.0.1:8189/v1/debug/session | python3 -m json.tool

# 3. Trigger a controlled test ring (only when ready for live speaker audio!)
curl -fsS -X POST http://127.0.0.1:8189/v1/debug/ring

# 4. Inspect Prometheus histograms & AEC delay/ERLE gauges
curl -fsS http://127.0.0.1:8189/metrics | grep '^home_voice_agent_'
```

During a live session, check `home_voice_agent_aec_delay_ms` in `/metrics` (or `aec_delay_ms` in `/v1/debug/session`) and set `AEC_STREAM_DELAY_MS` in `agent.env` near the observed steady-state acoustic delay (typically `120–160 ms` for PoE/Wi-Fi intercom doorbells).
