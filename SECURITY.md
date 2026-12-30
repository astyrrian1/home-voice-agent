# Security Policy

`home-voice-agent` interacts with untrusted outdoor audio and camera frames at a physical home entry point. Security boundaries are treated as first-class invariants.

## Built-In Security Boundaries

- **No Physical Access Controls:** The LLM tool schema (`CONCIERGE_TOOLS` in `src/home_voice_agent/prompts.py`) exposes **only** `notify_occupants` and `end_session`. Door locks, alarms, garage doors, and valves are never exposed to the voice agent.
- **Untrusted Porch Input Isolation:** Camera snapshots (`<untrusted_porch_camera_prefill>`) and visitor speech are never interpolated into `role="system"`. Occupancy counts and private household schedules are excluded from spoken prompts.
- **Indoor Smart-Speaker Injection Guard:** Before any announcement is sent to indoor speakers via `house_communications.speak`, `sanitize_indoor_announcement()` strips smart-assistant wake words (`Hey Google`, `Alexa`, `Hey Siri`, etc.) and neutralizes imperative unlock/disarm phrasing.
- **Actionable Notification Session Correlation:** Owner notification actions (`DOORBELL_AI_*`) require a non-empty `session_id` matching the currently active session tag (`doorbell_ai_<session_id>`), rejecting stale or unauthenticated empty-tag events.
- **Loopback-First Network Surface:** `LISTEN_HOST` defaults to `127.0.0.1` (`:8189`), `/v1/debug/*` endpoints enforce loopback client checks (`127.0.0.1` / `::1`), outbound `go2rtc` WebRTC uses empty `iceServers=[]` (no external STUN/TURN), and the Podman Quadlet runs `ReadOnly=true` with `NoNewPrivileges=true` as non-root `uid 10001`.
- **Fail-Closed Hardware Cutoff:** Opening the front door (`HA_DOOR_SENSOR_ENTITY`) or turning off `HA_ENABLED_ENTITY` terminates active mic capture and speaker output within a hard `<= 2.0s` deadline.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (such as prompt-injection bypasses affecting indoor announcements, network exposure flaws, or session-correlation bypasses).

Instead, report vulnerabilities privately via GitHub's **Report a vulnerability** advisory tab on the repository (or contact the repository maintainers directly). Include reproduction steps, affected configuration, and potential impact.
