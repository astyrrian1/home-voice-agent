FROM python:3.12.11-slim-trixie AS native-audio-builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        g++ \
        libwebrtc-audio-processing-dev \
        nlohmann-json3-dev \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY native/doorbell_webrtc_apm_worker.cc .
RUN g++ -std=c++17 -O2 -Wall -Wextra doorbell_webrtc_apm_worker.cc \
        -o /doorbell-webrtc-apm-worker \
        $(pkg-config --cflags --libs webrtc-audio-processing-1) \
    && printf '%s\n' '{"id":1,"type":"hello"}' \
        | /doorbell-webrtc-apm-worker --engine native_webrtc_apm --profile build-smoke \
        | grep '"ok":true'

FROM python:3.12.11-slim-trixie

LABEL org.opencontainers.image.title="home-voice-agent" \
    org.opencontainers.image.version="0.1.0" \
    org.opencontainers.image.description="Full-duplex, 100% local Halo AI doorbell voice agent on AMD HRX Loom." \
    org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    XDG_CACHE_HOME=/tmp \
    PROMPTS_DIR=/app/prompts \
    LOOM_LOCK_PATH=/app/locks/loom-models.json \
    ROCM_LOCK_PATH=/app/locks/rocm-models.json \
    SILERO_VAD_MODEL_PATH=/app/assets/silero_vad_v5.onnx

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libwebrtc-audio-processing-1-3 \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md SPEC.md ./
COPY locks ./locks
COPY stacks ./stacks
COPY assets ./assets
COPY prompts ./prompts
COPY src ./src
COPY scripts ./scripts
COPY --from=native-audio-builder /doorbell-webrtc-apm-worker /usr/local/bin/doorbell-webrtc-apm-worker

RUN pip install --no-cache-dir . \
    && adduser --disabled-password --gecos "" --uid 10001 --home /nonexistent --no-create-home appuser \
    && chown -R root:root /app

USER appuser

EXPOSE 8189

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-m", "home_voice_agent.healthcheck", "http://127.0.0.1:8189/healthz"]

CMD ["sh", "-c", "exec uvicorn home_voice_agent.main:app --host \"${LISTEN_HOST:-127.0.0.1}\" --port \"${LISTEN_PORT:-8189}\""]
