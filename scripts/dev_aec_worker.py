#!/usr/bin/env python3
"""Deterministic JSONL test/dev AEC subprocess speaking the doorbell-webrtc-apm-worker protocol.

Mirrors the C++ worker's stateful 45-tap polyphase 2/3 FIR anti-alias decimator (24 kHz -> 16 kHz)
and delay_ms / divergent_filter_fraction telemetry for local macOS verification.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import sys
from collections import deque

SAMPLE_RATE = 16000
FRAME_MS = 10
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

_PHASE0: tuple[float, ...] = (
    -0.000000000,
    -0.000208210,
    -0.000356328,
    0.003212206,
    -0.000759978,
    -0.013726598,
    0.013189363,
    0.034019515,
    -0.063175263,
    -0.056562858,
    0.301063475,
    0.566609351,
    0.301063475,
    -0.056562858,
    -0.063175263,
    0.034019515,
    0.013189363,
    -0.013726598,
    -0.000759978,
    0.003212206,
    -0.000356328,
    -0.000208210,
    -0.000000000,
)
_PHASE1: tuple[float, ...] = (
    -0.000008766,
    -0.000549632,
    0.001091264,
    0.003494230,
    -0.008699098,
    -0.007050940,
    0.034478972,
    -0.003127208,
    -0.099516132,
    0.089316740,
    0.490570573,
    0.490570573,
    0.089316740,
    -0.099516132,
    -0.003127208,
    0.034478972,
    -0.007050940,
    -0.008699098,
    0.003494230,
    0.001091264,
    -0.000549632,
    -0.000008766,
)


class _Polyphase24kTo16kResampler:
    """Stateful 45-tap Blackman-windowed sinc polyphase 2/3 FIR decimator."""

    def __init__(self) -> None:
        self._hist = [0.0] * len(_PHASE0)
        self._write_pos = 0
        self._phase = 0
        self._pending_skip = 0

    def reset(self) -> None:
        self._hist = [0.0] * len(_PHASE0)
        self._write_pos = 0
        self._phase = 0
        self._pending_skip = 0

    def process(self, samples: list[int]) -> list[int]:
        out: list[int] = []
        hist_len = len(self._hist)
        for sample in samples:
            self._hist[self._write_pos] = float(sample)
            self._write_pos = (self._write_pos + 1) % hist_len
            if self._pending_skip > 0:
                self._pending_skip -= 1
                continue
            taps = _PHASE0 if self._phase == 0 else _PHASE1
            acc = 0.0
            for j, coeff in enumerate(taps):
                idx = (self._write_pos + hist_len - 1 - j) % hist_len
                acc += coeff * self._hist[idx]
            if self._phase == 0:
                self._phase = 1
                self._pending_skip = 0
            else:
                self._phase = 0
                self._pending_skip = 1
            out.append(max(-32768, min(32767, round(acc))))
        return out


def _bytes_to_samples(raw: bytes) -> list[int]:
    even = len(raw) - (len(raw) % 2)
    return [s for (s,) in struct.iter_unpack("<h", raw[:even])]


def _samples_to_bytes(samples: list[int]) -> bytes:
    return b"".join(struct.pack("<h", max(-32768, min(32767, int(s)))) for s in samples)


def _resample_linear(samples: list[int], src_rate: int, dst_rate: int) -> list[int]:
    if src_rate == dst_rate or len(samples) < 2:
        return list(samples)
    out_count = max(1, round(len(samples) * dst_rate / src_rate))
    out: list[int] = []
    for idx in range(out_count):
        pos = idx * src_rate / dst_rate
        left = min(len(samples) - 1, math.floor(pos))
        right = min(len(samples) - 1, left + 1)
        frac = pos - left
        val = round(samples[left] * (1.0 - frac) + samples[right] * frac)
        out.append(max(-32768, min(32767, val)))
    return out


def _peak(samples: list[int]) -> int:
    return max((abs(s) for s in samples), default=0)


def _rms(samples: list[int]) -> int:
    if not samples:
        return 0
    return round(math.sqrt(sum(s * s for s in samples) / len(samples)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="dev_reference_aec")
    parser.add_argument("--profile", default="doorbell_default")
    parser.add_argument("--stream-delay-ms", type=int, default=160)
    args = parser.parse_args()

    delay_frames = max(0, args.stream_delay_ms // FRAME_MS)
    render_history: deque[list[int]] = deque(maxlen=max(64, delay_frames + 32))
    render_resampler = _Polyphase24kTo16kResampler()
    capture_resampler = _Polyphase24kTo16kResampler()
    render_frames = 0
    capture_frames = 0
    reference_ready = False

    def capabilities() -> dict[str, object]:
        return {
            "engine": args.engine,
            "profile": args.profile,
            "internal_frame_ms": FRAME_MS,
            "aec_enabled": True,
            "noise_suppression_enabled": True,
            "automatic_gain_control_enabled": False,
            "high_pass_filter_enabled": True,
            "resampler": "polyphase_fir_2_3_45tap_blackman",
            "capabilities": {
                "aec": True,
                "noise_suppression": True,
                "automatic_gain_control": False,
                "high_pass_filter": True,
                "anti_alias_resampler": True,
                "frame_ms": FRAME_MS,
            },
        }

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        msg_type = req.get("type")
        if msg_type == "hello":
            res = capabilities()
            res["reference_ready"] = reference_ready
            sys.stdout.write(json.dumps({"id": req_id, "ok": True, "result": res}) + "\n")
            sys.stdout.flush()
        elif msg_type == "render":
            pcm = base64.b64decode(req.get("audio_b64", ""))
            src_rate = int(req.get("sample_rate", 16000))
            raw_samples = _bytes_to_samples(pcm)
            samples = (
                render_resampler.process(raw_samples)
                if src_rate == 24000
                else _resample_linear(raw_samples, src_rate, SAMPLE_RATE)
            )
            for offset in range(0, len(samples), FRAME_SAMPLES):
                frame = samples[offset : offset + FRAME_SAMPLES]
                if len(frame) < FRAME_SAMPLES:
                    frame = frame + [0] * (FRAME_SAMPLES - len(frame))
                render_history.append(frame)
                render_frames += 1
            reference_ready = render_frames > 0
            res = capabilities()
            res.update(
                {
                    "reference_ready": reference_ready,
                    "render_frames": render_frames,
                    "render_peak": _peak(samples),
                    "render_rms": _rms(samples),
                }
            )
            sys.stdout.write(json.dumps({"id": req_id, "ok": True, "result": res}) + "\n")
            sys.stdout.flush()
        elif msg_type == "capture":
            pcm = base64.b64decode(req.get("audio_b64", ""))
            src_rate = int(req.get("sample_rate", 16000))
            raw_samples = _bytes_to_samples(pcm)
            samples = (
                capture_resampler.process(raw_samples)
                if src_rate == 24000
                else _resample_linear(raw_samples, src_rate, SAMPLE_RATE)
            )
            cap_peak = _peak(samples)
            cap_rms = _rms(samples)
            cleaned: list[int] = []
            echo_energy = 0.0
            out_energy = 0.0
            total_sub_frames = max(1, math.ceil(len(samples) / FRAME_SAMPLES))
            for frame_idx, offset in enumerate(range(0, len(samples), FRAME_SAMPLES)):
                frame = samples[offset : offset + FRAME_SAMPLES]
                capture_frames += 1
                frames_from_end = (total_sub_frames - 1 - frame_idx) + delay_frames
                if reference_ready and len(render_history) > frames_from_end:
                    ref_idx = len(render_history) - 1 - frames_from_end
                    hist_tail = list(render_history)
                    win_lo = max(0, ref_idx - 1)
                    win_hi = min(len(hist_tail), ref_idx + 2)
                    flat_ref: list[int] = []
                    base_start = 0
                    for h_i in range(win_lo, win_hi):
                        if h_i == ref_idx:
                            base_start = len(flat_ref)
                        flat_ref.extend(hist_tail[h_i])
                    if win_hi == len(hist_tail):
                        flat_ref.extend([0] * 12)
                    best_sub: list[int] | None = None
                    best_energy = float("inf")
                    best_echo_e = 0.0
                    for lag in range(
                        max(0, base_start - 12),
                        min(base_start + 13, len(flat_ref) - len(frame) + 1),
                    ):
                        cand = flat_ref[lag : lag + len(frame)]
                        if len(cand) < len(frame):
                            continue
                        ref_power = sum(r * r for r in cand) or 1
                        dot = sum(c * r for c, r in zip(frame, cand, strict=False))
                        gain = max(0.0, min(1.2, dot / ref_power))
                        sub_cand = [
                            max(-32768, min(32767, round(c - gain * r)))
                            for c, r in zip(frame, cand, strict=False)
                        ]
                        res_e = sum(s * s for s in sub_cand)
                        if res_e < best_energy:
                            best_energy = res_e
                            best_sub = sub_cand
                            best_echo_e = sum((gain * r) ** 2 for r in cand)
                    if best_sub is not None:
                        echo_energy += best_echo_e
                        out_energy += best_energy
                        cleaned.extend(best_sub)
                    else:
                        cleaned.extend(frame)
                        out_energy += sum(s * s for s in frame)
                else:
                    cleaned.extend(frame)
                    out_energy += sum(s * s for s in frame)
            out_peak = _peak(cleaned)
            out_rms = _rms(cleaned)
            residual_ratio = (out_rms / cap_rms) if cap_rms > 0 else 0.0
            erle = (
                20.0 * math.log10(cap_rms / max(1, out_rms))
                if cap_rms > 0 and reference_ready
                else 0.0
            )
            total_e = echo_energy + out_energy
            echo_likelihood = (
                min(1.0, (echo_energy / total_e) * 0.15)
                if total_e > 0 and out_rms < 400
                else (0.65 if echo_energy > out_energy * 4 and out_rms >= 400 else 0.05)
            )
            voice_detected = out_rms >= 350 and echo_likelihood < 0.35
            res = capabilities()
            res.update(
                {
                    "reason": args.engine,
                    "output_audio_b64": base64.b64encode(_samples_to_bytes(cleaned)).decode(
                        "ascii"
                    ),
                    "reference_ready": reference_ready,
                    "render_frames": render_frames,
                    "capture_frames": capture_frames,
                    "capture_peak": cap_peak,
                    "capture_rms": cap_rms,
                    "output_peak": out_peak,
                    "output_rms": out_rms,
                    "residual_echo_ratio": round(residual_ratio, 4),
                    "echo_return_loss_enhancement_db": round(max(0.0, erle), 3),
                    "residual_echo_likelihood": round(echo_likelihood, 4),
                    "delay_ms": args.stream_delay_ms,
                    "divergent_filter_fraction": 0.0,
                    "voice_detected": voice_detected,
                    "suppressed": cap_rms > 0 and out_rms < cap_rms * 0.35,
                }
            )
            sys.stdout.write(json.dumps({"id": req_id, "ok": True, "result": res}) + "\n")
            sys.stdout.flush()
        elif msg_type == "reset":
            raw_delay = req.get("stream_delay_ms")
            if isinstance(raw_delay, int) and not isinstance(raw_delay, bool):
                args.stream_delay_ms = max(0, min(500, raw_delay))
                delay_frames = max(0, args.stream_delay_ms // FRAME_MS)
                render_history = deque(maxlen=max(64, delay_frames + 32))
            else:
                render_history.clear()
            render_resampler.reset()
            capture_resampler.reset()
            reference_ready = False
            render_frames = 0
            capture_frames = 0
            sys.stdout.write(
                json.dumps(
                    {
                        "id": req_id,
                        "ok": True,
                        "result": {"reset": True, "stream_delay_ms": args.stream_delay_ms},
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
        elif msg_type == "shutdown":
            sys.stdout.write(
                json.dumps({"id": req_id, "ok": True, "result": {"shutdown": True}}) + "\n"
            )
            sys.stdout.flush()
            return 0
        else:
            sys.stdout.write(
                json.dumps({"id": req_id, "ok": False, "error": f"unknown_message_type:{msg_type}"})
                + "\n"
            )
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
