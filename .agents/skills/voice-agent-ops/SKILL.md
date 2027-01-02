---
name: voice-agent-ops
description: >-
  Operational runbook for home-voice-agent container builds, Quadlet hardening,
  single-KFD GPU coexistence, staging benchmark leases, and safe per-zone canary
  rollouts. Load before touching Containerfile, quadlet/, deployment scripts,
  live GPU serving, or zone override configs.
---

# Home Voice Agent — Container, GPU & Canary Operations

Use this skill whenever building images, modifying runtime hardening, running live GPU staging benchmarks, or promoting voice-stack changes to live zones.

## 1. Containerfile & Quadlet Safety Invariants

Verified automatically by `tests/test_packaging_invariants.py`:
- Pin base images (`-slim-trixie`); never use `:latest` tags in `Containerfile` or `quadlet/home-voice-agent.container`.
- Compile `native/doorbell_webrtc_apm_worker.cc` against `webrtc-audio-processing-1`, own `/app` as `root:root`, copy `assets/` and `prompts/`, run as `USER appuser`, and expose `8189`.
- Quadlet must enforce:
  - `LISTEN_HOST=127.0.0.1`
  - `PASSIVE_MODE=true` default (do not override in Quadlet)
  - `ReadOnly=true`, `XDG_CACHE_HOME=/tmp`, `NoNewPrivileges=true`
  - `Requires=halo-voice-agent-firewall.service`
  - Health probe against `127.0.0.1:8189/readyz` with `HealthOnFailure=restart`
- Use RFC 5737 (`192.0.2.x`) or `127.0.0.1` in `.env.example` and documentation; never hardcode private LAN addresses or tokens.

## 2. Single-KFD GPU Coexistence Rules

On unified AMD GPU hosts configured with `maximum_queue_count=1`:
1. **Never launch a second GPU `loom-serve` process** alongside an active unified serving process. Always verify KFD process count (`1` process, `3` queues) before and after work.
2. **Exclusive staging lease for benchmarks:** Stop/pause live contention only through the host's exclusive GPU lease manager for the duration of the benchmark run. Never run latency benchmarks against a contended GPU.
3. **Always restore and verify production after staging work:** Confirm the unified server is active, all configured models appear in `/v1/models`, `1` KFD process is present, and `/healthz` + `/readyz` + `/v1/stack` return HTTP `200` on `127.0.0.1:8189`.
4. **Never overwrite a live running binary in place:** Stage consolidated/candidate binaries under a versioned or `-consolidated` filename until a planned restart/cutover.

## 3. Safe Per-Zone Canary Rollout & Rollback

1. Keep private overlays (`zones.yaml`, `profile.yaml`, `.env`, `prompts/local/`) strictly outside git.
2. Canary a new model/TTS stack on a **single low-risk zone** via per-zone `llm_model` / `tts_model` overrides in `zones.yaml` before changing the global default in `profile.yaml`.
3. Verify live behavior after restart:
   - `curl -sf http://127.0.0.1:8189/healthz`
   - `curl -sf http://127.0.0.1:8189/readyz`
   - `curl -sf http://127.0.0.1:8189/v1/stack`
   - Real audio round-trip smoke check (input speech or event trigger -> expected tool call -> audible output -> barge-in interrupt).
4. **Rollback:** Remove the per-zone override (or restore the previous `profile.yaml` stack ID) and restart the service; keep rollback steps documented alongside any live rollout change.
