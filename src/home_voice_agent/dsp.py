from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import AsyncIterator
from typing import Any

OUTPUT_SAMPLE_RATE = 24000
CAPTURE_SAMPLE_RATE = 16000
FRAME_DURATION_SECONDS = 0.020
FRAME_BYTES_24K = int(OUTPUT_SAMPLE_RATE * FRAME_DURATION_SECONDS) * 2  # 960 bytes (20 ms)
CAPTURE_CHUNK_BYTES_16K = int(CAPTURE_SAMPLE_RATE * 0.040) * 2  # 1280 bytes (40 ms)
MIN_CAPTURE_FRAME_BYTES_16K = int(CAPTURE_SAMPLE_RATE * 0.010) * 2  # 320 bytes (10 ms)


def comfort_wakeup_frame(*, frame_bytes: int = FRAME_BYTES_24K, peak: int = 36) -> bytes:
    """Build an inaudible -59 dBFS zero-DC dither frame (>1 G.711 pcmu step) to wake speaker squelch."""
    clamped = max(1, min(128, int(peak)))
    samples = max(0, int(frame_bytes) // 2)
    out = bytearray()
    state = 0x5A17
    for idx in range(samples):
        state = (1103515245 * state + 12345) & 0x7FFF_FFFF
        mag = ((state >> 16) % clamped) + 1
        val = mag if (idx % 2 == 0) else -mag
        out.extend(struct.pack("<h", val))
    return bytes(out)


def pcm16_rms(pcm: bytes) -> float:
    """Compute RMS amplitude of 16-bit signed little-endian mono PCM."""
    even = len(pcm) - (len(pcm) % 2)
    if even <= 0:
        return 0.0
    count = even // 2
    total = sum(s * s for (s,) in struct.iter_unpack("<h", pcm[:even]))
    return math.sqrt(total / count)


def normalize_go2rtc_audio_rtsp_url(rtsp_url: str) -> str:
    """Request audio-only SDP (?audio) from go2rtc when no RTSP track filter is specified."""
    trimmed = rtsp_url.strip()
    if trimmed.lower().startswith(("rtsp://", "rtsps://")) and "?" not in trimmed:
        return f"{trimmed}?audio"
    return trimmed


def apply_soft_limiter_pcm16(pcm: bytes, *, ceiling_ratio: float = 0.85) -> bytes:
    """Scale hot frames smoothly below G.711 pcmu / speaker amp saturation (+/-27850)."""
    even = len(pcm) - (len(pcm) % 2)
    if even <= 0:
        return b""
    samples = [s for (s,) in struct.iter_unpack("<h", pcm[:even])]
    peak = max((abs(s) for s in samples), default=0)
    ceiling = round(32767 * ceiling_ratio)
    if peak <= ceiling or peak <= 0:
        return pcm[:even]
    scale = ceiling / peak
    return b"".join(struct.pack("<h", round(s * scale)) for s in samples)


async def iter_exact_pcm_chunks(
    reader: asyncio.StreamReader,
    chunk_bytes: int = CAPTURE_CHUNK_BYTES_16K,
) -> AsyncIterator[bytes]:
    """Read strictly sample-aligned fixed PCM16 chunks from an async byte reader."""
    aligned = max(2, int(chunk_bytes) - (int(chunk_bytes) % 2))
    while True:
        try:
            chunk = await reader.readexactly(aligned)
        except asyncio.IncompleteReadError as exc:
            even_len = len(exc.partial) - (len(exc.partial) % 2)
            if even_len >= MIN_CAPTURE_FRAME_BYTES_16K:
                yield exc.partial[:even_len]
            break
        if not chunk:
            break
        yield chunk


class Pcm24kTempoFilter:
    """Streaming pitch-preserving tempo filter for 24 kHz mono s16 PCM using PyAV atempo."""

    def __init__(self, tempo: float) -> None:
        parsed_tempo = float(tempo)
        if not math.isfinite(parsed_tempo) or not (0.5 <= parsed_tempo <= 100.0):
            raise ValueError(f"tempo must be finite and in [0.5, 100.0], got {tempo!r}")
        self.tempo = parsed_tempo
        self._passthrough = abs(self.tempo - 1.0) <= 1e-3
        self._carry = bytearray()
        self._pts = 0
        self._flushed = False
        self._av: Any = None
        self._graph: Any = None

    def _ensure_graph(self) -> tuple[Any, Any]:
        if self._graph is None:
            import av
            from av.filter import Graph

            graph = Graph()
            src = graph.add_abuffer(
                format="s16",
                sample_rate=OUTPUT_SAMPLE_RATE,
                layout="mono",
            )
            atempo = graph.add("atempo", f"{self.tempo:.4f}")
            sink = graph.add("abuffersink")
            src.link_to(atempo)
            atempo.link_to(sink)
            graph.configure()
            self._av = av
            self._graph = graph
        return self._av, self._graph

    def _drain(self, av_mod: Any, graph: Any) -> bytes:
        out = bytearray()
        while True:
            try:
                frame = graph.pull()
            except (av_mod.BlockingIOError, av_mod.EOFError):
                break
            sample_bytes = int(frame.samples) * 2
            if sample_bytes > 0:
                out.extend(bytes(frame.planes[0])[:sample_bytes])
        return bytes(out)

    def push(self, pcm: bytes) -> bytes:
        if self._passthrough:
            return pcm
        if not pcm or self._flushed:
            return b""
        self._carry.extend(pcm)
        even_len = len(self._carry) - (len(self._carry) % 2)
        if even_len <= 0:
            return b""
        aligned = bytes(self._carry[:even_len])
        del self._carry[:even_len]
        n_samples = even_len // 2
        av_mod, graph = self._ensure_graph()
        frame = av_mod.AudioFrame(format="s16", layout="mono", samples=n_samples)
        frame.sample_rate = OUTPUT_SAMPLE_RATE
        frame.pts = self._pts
        frame.planes[0].update(aligned)
        self._pts += n_samples
        graph.push(frame)
        return self._drain(av_mod, graph)

    def flush(self) -> bytes:
        if self._passthrough or self._flushed or self._graph is None:
            self._flushed = True
            self._carry.clear()
            return b""
        self._flushed = True
        self._carry.clear()
        self._graph.push(None)
        return self._drain(self._av, self._graph)


class LeadingSilenceTrimmer:
    """Trim leading digital silence from streaming 24 kHz PCM while preserving consonant onset."""

    def __init__(
        self,
        *,
        frame_bytes: int = FRAME_BYTES_24K,
        rms_threshold: float = 24.0,
        lookback_frames: int = 1,
        max_trim_frames: int = 15,
    ) -> None:
        self._frame_bytes = max(2, int(frame_bytes) - (int(frame_bytes) % 2))
        self._rms_threshold = max(0.0, float(rms_threshold))
        self._lookback_frames = max(0, int(lookback_frames))
        self._max_trim_frames = max(0, int(max_trim_frames))
        self._buf = bytearray()
        self._held: list[bytes] = []
        self._passthrough = self._max_trim_frames == 0

    def push(self, pcm: bytes) -> bytes:
        if not pcm:
            return b""
        if self._passthrough:
            return pcm
        self._buf.extend(pcm)
        while len(self._buf) >= self._frame_bytes:
            frame = bytes(self._buf[: self._frame_bytes])
            del self._buf[: self._frame_bytes]
            if pcm16_rms(frame) >= self._rms_threshold:
                self._passthrough = True
                tail = (
                    self._held[-self._lookback_frames :]
                    if self._lookback_frames > 0
                    else []
                )
                self._held.clear()
                rem = bytes(self._buf)
                self._buf.clear()
                return b"".join([*tail, frame, rem])
            self._held.append(frame)
            if len(self._held) > self._max_trim_frames:
                # Cap trimmed silence so long leading pauses cannot starve subsequent chunks
                self._passthrough = True
                emit = self._held[-1]
                self._held.clear()
                rem = bytes(self._buf)
                self._buf.clear()
                return emit + rem
        return b""

    def flush(self) -> bytes:
        if self._passthrough:
            return b""
        # Stream ended without exceeding threshold (e.g. quiet clip or tiny mock PCM):
        # emit all buffered audio untouched so nothing is lost.
        out = b"".join(self._held) + bytes(self._buf)
        self._held.clear()
        self._buf.clear()
        self._passthrough = True
        return out
