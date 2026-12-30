#!/usr/bin/env python3
"""Sweep candidate WebRTC APM stream_delay_ms values to maximize ERLE dB on loopback audio."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import struct
import sys
import wave
from pathlib import Path

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def _read_wav_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit mono PCM WAV")
        return wf.readframes(wf.getnframes()), wf.getframerate()


def _synthetic_delayed_pair(
    delay_ms: int = 160, duration_ms: int = 1200
) -> tuple[bytes, int, bytes, int]:
    r_samples = 24000 * duration_ms // 1000
    c_samples = 16000 * duration_ms // 1000
    lag_samples_16k = 16000 * delay_ms // 1000
    r_pcm = b"".join(
        struct.pack("<h", round(8000 * math.sin(2.0 * math.pi * 480.0 * i / 24000)))
        for i in range(r_samples)
    )
    c_pcm = b"".join(
        struct.pack(
            "<h",
            0
            if i < lag_samples_16k
            else round(4500 * math.sin(2.0 * math.pi * 480.0 * (i - lag_samples_16k) / 16000)),
        )
        for i in range(c_samples)
    )
    return r_pcm, 24000, c_pcm, 16000


async def sweep_delays(
    *,
    render_pcm: bytes,
    render_rate: int,
    capture_pcm: bytes,
    capture_rate: int,
    worker_command: str,
    require_native: bool,
    delays_ms: list[int],
) -> dict[str, object]:
    render_step = (render_rate * 2 * 40) // 1000
    capture_step = (capture_rate * 2 * 40) // 1000
    steps = min(len(render_pcm) // render_step, len(capture_pcm) // capture_step)
    results: list[dict[str, float | int]] = []

    for delay in delays_ms:
        client = WebRtcApmClient(
            command=worker_command,
            stream_delay_ms=delay,
            require_native_engine=require_native,
        )
        await client.start()
        erles: list[float] = []
        residuals: list[float] = []
        try:
            for idx in range(steps):
                r_chunk = render_pcm[idx * render_step : (idx + 1) * render_step]
                c_chunk = capture_pcm[idx * capture_step : (idx + 1) * capture_step]
                await client.observe_render(r_chunk, sample_rate=render_rate)
                frame = await client.process_capture(c_chunk, sample_rate=capture_rate)
                if idx >= 6:
                    erles.append(frame.erle_db)
                    residuals.append(frame.residual_echo_ratio)
        finally:
            await client.stop()
        avg_erle = sum(erles) / max(1, len(erles))
        avg_res = sum(residuals) / max(1, len(residuals))
        results.append(
            {
                "stream_delay_ms": delay,
                "mean_erle_db": round(avg_erle, 3),
                "mean_residual_ratio": round(avg_res, 4),
            }
        )

    best = max(results, key=lambda r: float(r["mean_erle_db"]))
    return {
        "recommended_stream_delay_ms": best["stream_delay_ms"],
        "best": best,
        "candidates": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-wav", type=Path, default=None)
    parser.add_argument("--capture-wav", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--min-ms", type=int, default=80)
    parser.add_argument("--max-ms", type=int, default=240)
    parser.add_argument("--step-ms", type=int, default=40)
    args = parser.parse_args()

    cfg = Settings()
    if args.render_wav and args.capture_wav:
        r_pcm, r_rate = _read_wav_pcm(args.render_wav)
        c_pcm, c_rate = _read_wav_pcm(args.capture_wav)
        worker_cmd = cfg.aec_worker_command
        req_native = cfg.aec_require_native_engine
    elif args.self_test:
        r_pcm, r_rate, c_pcm, c_rate = _synthetic_delayed_pair(delay_ms=160)
        worker_cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}"
        req_native = True
    else:
        parser.error("Provide --render-wav and --capture-wav (or --self-test)")

    delays = list(range(max(0, args.min_ms), min(500, args.max_ms) + 1, max(10, args.step_ms)))
    report = asyncio.run(
        sweep_delays(
            render_pcm=r_pcm,
            render_rate=r_rate,
            capture_pcm=c_pcm,
            capture_rate=c_rate,
            worker_command=worker_cmd,
            require_native=req_native,
            delays_ms=delays,
        )
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
