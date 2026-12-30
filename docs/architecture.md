# Architecture & Implementation Design

`home-voice-agent` is a **100% local, cascaded full-duplex voice concierge** designed for AMD Strix Halo (`gfx1151`) running **HRX Loom**, integrated with **Frigate / `go2rtc`** and **Home Assistant**.

*(All example IP addresses use RFC 5737 `192.0.2.x` documentation ranges.)*

---

## 1. Decoupled Port Seams & End-to-End Topology

The core `DoorbellOrchestrator` depends on three thin `typing.Protocol` interfaces in [`src/home_voice_agent/ports.py`](../src/home_voice_agent/ports.py)—no plugin registry or DI framework required:

| Protocol | Default Adapter | Swappable Alternative |
| :--- | :--- | :--- |
| **`HomePlatform`** | `HomeAssistantBridge` (`HOME_PLATFORM=homeassistant`) | `StandalonePlatform` (`HOME_PLATFORM=standalone` or `webhook`, zero-HA + optional JSON `WEBHOOK_URL`) |
| **`VoiceEngine`** | `LoomConversationEngine` (`INFERENCE_BACKEND=loom`) | `OpenAICompatEngine` (`INFERENCE_BACKEND=openai_compat` with `STT_URL`/`LLM_URL`/`TTS_URL`) or `rocm` |
| **`MediaTransport`** | `Go2RtcBridge` (WebRTC PCMU + Opus / PyAV + snapshot) | Any implementation providing `iter_mic_pcm16_16k`, `ensure_talk_drain`, `stop_talk_drain`, `fetch_snapshot_jpeg`, `describe_streams` |

Event ingress is similarly decoupled: Frigate MQTT (`FRIGATE_MQTT_HOST`) and Home Assistant WebSocket listeners are optional, and any NVR or automation can push ring, person, door, and owner-action events over the documented OpenAPI 3.1 endpoints (`/v1/events/ring`, `/v1/events/person`, `/v1/events/door`, `/v1/events/owner-action`).

```mermaid
flowchart LR
    subgraph Porch["Doorbell Camera (192.0.2.50)"]
        CAM["IP Doorbell<br/>(Mic + Speaker + Button)"]
    end

    subgraph FrigateHost["Frigate + go2rtc (192.0.2.20)"]
        GO2RTC["go2rtc<br/>RTSP + On-Demand Opus<br/>WebRTC Mic &amp; Backchannel"]
        FRIGATE["Frigate NVR<br/>Person Detection + MQTT"]
    end

    subgraph InferenceHost["Inference Host (192.0.2.10, AMD Strix Halo gfx1151)"]
        AGENT["home-voice-agent<br/>(Container :8189 loopback)"]
        AEC["doorbell-webrtc-apm-worker<br/>(Native C++17 WebRTC APM)"]

        subgraph LoomServices["Loopback Local Inference (127.0.0.1)"]
            STT["loom-serve :13320<br/>granite-speech-5.0-470m<br/>(~25 ms STT)"]
            LLM["loom-serve :13321<br/>gemma-4-E4B-it<br/>(~45 ms TTFT, KV cache)"]
            TTS["kokoro-tts-loom :13323<br/>Kokoro-82M Packed BF16<br/>(~89 ms / 33x RT)"]
        end
    end

    subgraph HAHost["Home Assistant (192.0.2.30)"]
        HA["HA Core<br/>WebSocket + REST"]
        PHONE["Mobile Companion App<br/>Grouped Snapshot + BigText Transcript<br/>+ Quick Actions / Reply"]
        SPK["Indoor House Speakers<br/>(HA_ANNOUNCE_SERVICE, default tts.speak)"]
    end

    CAM <-->|"RTSP / HTTP-FLV / Backchannel"| GO2RTC
    GO2RTC -->|"WebRTC Opus Mic (inbound)"| AGENT
    AGENT -->|"WebRTC PCMU Speaker (outbound)"| GO2RTC
    GO2RTC -->|"Snapshot JPEG"| AGENT
    FRIGATE -->|"MQTT frigate/events"| AGENT

    AGENT <-->|"10 ms PCM frames (JSONL stdio)"| AEC
    AGENT -->|"16 kHz PCM"| STT
    AGENT -->|"Streaming SSE + Tools + KV Ckpt"| LLM
    AGENT -->|"Clause Text + Inline IPA"| TTS

    HA <-->|"WS subscribe_trigger + actions"| AGENT
    HA --> PHONE
    HA --> SPK
```

---

## 2. Full-Duplex Audio, Acoustic AEC & Barge-In Pipeline

Echo cancellation is handled purely at the acoustic layer (native WebRTC APM + continuous render reference clock + echo-tail gate), enabling natural mid-sentence barge-in with zero lexical echo guessing.

```mermaid
flowchart LR
    MIC["WebRTC Opus Mic<br/>(16 kHz PCM16)"] --> APM["WebRtcApmClient<br/>(Native WebRTC APM<br/>10 ms frames, delay=120 ms<br/>AEC + HPF + NS + 2/3 FIR)"]

    TTS_IN["TTS Engine<br/>(24 kHz PCM16)"] --> SQ["DoorbellSpeakerQueue<br/>20 ms Pacing + Pre-roll (2 frames)<br/>Generation Fence + Delayed Render"]
    SQ -->|"24 kHz Render Ref<br/>(360 ms lead)"| APM
    SQ -->|"8 kHz PCMU RTP"| WEBRTC_OUT["go2rtc WebRTC<br/>Backchannel"]

    APM -->|"Echo-Cancelled<br/>16 kHz Audio + Silero VAD"| BARGE["FullDuplexBargeInController<br/>END_SILENCE_MS=320<br/>Echo-Tail Gate (1300 ms)<br/>300 ms Pre-roll Buffer"]

    BARGE -->|"Barge-In Detected"| CANCEL["Cancel Active Generation<br/>Flush Speaker Queue<br/>Abort In-Flight LLM/TTS"]
    BARGE -->|"Utterance Complete"| TURN["Orchestrator Turn<br/>(STT -> LLM -> TTS)"]
```

---

## 3. Unified Agent-Orchestrated Conversation Loop

One unified Gemma 4 tool-calling loop handles visitor speech, 6 s silence heartbeats, porch-empty departures, and owner quick-actions — deciding dynamically when to speak, notify the household, stay silent (with KV-cache rollback), or close the session.

```mermaid
sequenceDiagram
    participant V as Visitor / Camera
    participant O as DoorbellOrchestrator
    participant L as Gemma-4-E4B (Loom KV)
    participant T as Kokoro-82M / Qwen3-TTS
    participant H as Home Assistant / Phone

    V->>O: Button press OR qualified Frigate person
    par Zero-Latency Greeting
        O->>V: Play pre-warmed cached greeting (0 ms wait)
    and Background Context Prefill
        O->>L: Snapshot JPEG + trusted_environment_context<br/>(local clock, sun, weather) -> KV checkpoint
    and Mobile Alert
        O->>H: Post initial notification + camera image
    end

    loop Unified Event Loop
        alt Visitor speaks
            V->>O: Echo-cancelled utterance (END_SILENCE_MS=320)
            O->>L: Granite STT (~25 ms) -> Gemma SSE (~45 ms TTFT)
        else 6 s Silence Heartbeat
            O->>L: [EVENT: visitor_silent_6s]
        else Frigate Person Departed
            O->>L: [EVENT: porch_empty] (20 s hard failsafe)
        else Owner Quick-Action Button
            H->>O: DOORBELL_AI_WAIT / ASK_REASON / LEAVE / REPLY
            O->>L: Owner cue (or verbatim typed Reply)
        end

        alt Pure stay_silent tool call
            L-->>O: stay_silent() -> rollback KV checkpoint (zero history bloat)
        else Tool call (notify_occupants / end_session) + Spoken reply
            L-->>O: Stream tokens -> First-clause splitter<br/>(punctuation >=28c, conjunction >=48c, word >=76c)
            O->>T: Synthesize clause (speed + inline IPA, ~89 ms)
            T-->>V: Stream 24 kHz -> 8 kHz PCMU over WebRTC
            O->>H: Pin grouped _snap image once + update BigTextStyle transcript
        end
    end

    O->>O: stop_active_session() -> note_session_ended() arms 30 s Frigate cooldown
    O->>H: Final "(Ended)" BigTextStyle transcript (strip dead action buttons)
```

---

## 4. Security & Reliability Boundaries

- **Zero physical-entry surface:** No lock, alarm, garage, or access-control tools exist in the tool schema; visitor speech and camera `SCENE:` descriptions are treated strictly as untrusted input.
- **Indoor speaker wake-word sanitization:** `sanitize_indoor_announcement` strips smart-speaker wake phrases (`Alexa`, `Hey Google`, `Hey Siri`) and imperative unlock/disarm commands before invoking `HA_ANNOUNCE_SERVICE` (default `tts.speak`).
- **Door-open & post-session cooldowns:** Opening the door cancels any active session within `<= 2.0 s` and suppresses person re-triggers; ending any session arms a 30 s person cooldown without ever blocking physical doorbell presses.
- **Silence & empty-porch failsafes:** `MAX_CONSECUTIVE_SILENCE_TICKS=8` and `EMPTY_PORCH_HARD_CLOSE_SECONDS=20.0` prevent runaway sessions even if the model repeatedly calls `stay_silent`.
- **Event API & fail-closed readiness:** `/v1/events/*` requires `Authorization: Bearer $EVENT_API_TOKEN` whenever configured (or loopback `127.0.0.1` / `::1` when unset) and honors `PASSIVE_MODE=true` with zero side effects; `/readyz` returns HTTP `503` unless the active inference backend and native 10 ms WebRTC APM worker are verified and healthy.
