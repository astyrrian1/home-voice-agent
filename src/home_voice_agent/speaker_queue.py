from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from .aec import WebRtcApmClient
from .dsp import (
    FRAME_BYTES_24K,
    FRAME_DURATION_SECONDS,
    OUTPUT_SAMPLE_RATE,
    apply_soft_limiter_pcm16,
    comfort_wakeup_frame,
    pcm16_rms,
)

BURST_PREROLL_IDLE_FRAMES = (
    50  # >=1000 ms of keepalive silence triggers inter-turn speaker wake preroll
)


@dataclass(frozen=True)
class _QueuedAudioFrame:
    generation_id: int
    pcm: bytes
    is_eof: bool = False


class DoorbellSpeakerQueue:
    """Generation-tagged 24 kHz speaker queue feeding WebRTC SpeakerMediaTrack and AEC render."""

    def __init__(
        self,
        *,
        session_id: str,
        aec: WebRtcApmClient | None = None,
        pace_realtime: bool = True,
        keepalive_silence: bool = False,
        initial_silence_preroll_seconds: float = 0.0,
        burst_preroll_frames: int = 0,
        jitter_buffer_frames: int = 0,
        jitter_max_hold_seconds: float = 0.82,
        wait_for_talk_ready: bool = False,
        talk_ready_max_wait_seconds: float = 6.0,
        post_ready_settle_frames: int = 7,
        aec_render_lead_ms: int = 0,
        on_speech_frame_rendered: Callable[[float], None] | None = None,
        max_frames: int = 1500,  # 30s bounded queue
    ) -> None:
        self.session_id = session_id
        self._aec = aec
        self._pace_realtime = pace_realtime
        self._keepalive_silence = keepalive_silence
        self._initial_silence_preroll_seconds = max(0.0, float(initial_silence_preroll_seconds))
        self._burst_preroll_frames = max(0, int(burst_preroll_frames))
        self._jitter_buffer_frames = max(0, int(jitter_buffer_frames))
        self._jitter_max_hold_seconds = max(0.0, float(jitter_max_hold_seconds))
        self._talk_ready_max_wait_seconds = max(0.1, float(talk_ready_max_wait_seconds))
        self._post_ready_settle_frames = max(0, int(post_ready_settle_frames))
        self._talk_ready = asyncio.Event()
        if not wait_for_talk_ready:
            self._talk_ready.set()
        self._aec_render_lead_s = max(0.0, float(aec_render_lead_ms) / 1000.0)
        self._on_speech_frame_rendered = on_speech_frame_rendered
        self._max_frames = max(50, int(max_frames))
        self._frames: deque[_QueuedAudioFrame] = deque()
        self._pcm_remainder = bytearray()
        self._remainder_gen: int = -1
        self._completed_generations: set[int] = set()
        self._gen_hold_hints: dict[int, tuple[int, float]] = {}
        self._burst_first_queued_at: float | None = None
        self._delayed_render: deque[tuple[float, bytes]] = deque()
        self._min_generation_id: int = 0
        self._closed: bool = False
        self._abort_stream_epoch: int = 0
        self._reader_epoch: int = 0
        self.reader_active: bool = False
        self.last_yield_at: float = 0.0
        self.last_speech_frame_at: float = 0.0
        self.last_speech_rms: float = 0.0
        self._wake = asyncio.Event()

    @property
    def talk_ready(self) -> bool:
        return self._talk_ready.is_set()

    def mark_talk_ready(self) -> None:
        """Signal that go2rtc WebRTC backchannel is established and ready for wake preroll."""
        self._talk_ready.set()

    @property
    def queued_frames(self) -> int:
        return sum(1 for f in self._frames if not f.is_eof)

    @property
    def stream_epoch(self) -> int:
        return self._abort_stream_epoch

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _append_exact_frame(self, pcm_960: bytes, *, generation_id: int) -> None:
        limited = apply_soft_limiter_pcm16(pcm_960)
        if not self._frames and self._burst_first_queued_at is None:
            self._burst_first_queued_at = time.monotonic()
        if len(self._frames) >= self._max_frames:
            self._frames.popleft()
        self._frames.append(_QueuedAudioFrame(generation_id=generation_id, pcm=limited))

    def enqueue_pcm24k(self, pcm24k: bytes, *, generation_id: int) -> int:
        if self._closed or generation_id < self._min_generation_id or not pcm24k:
            return 0
        if self._remainder_gen != generation_id:
            if self._pcm_remainder and self._remainder_gen >= self._min_generation_id:
                self.flush_generation_tail(generation_id=self._remainder_gen)
            self._pcm_remainder.clear()
            self._remainder_gen = generation_id

        self._pcm_remainder.extend(pcm24k)
        added = 0
        while len(self._pcm_remainder) >= FRAME_BYTES_24K:
            chunk = bytes(self._pcm_remainder[:FRAME_BYTES_24K])
            del self._pcm_remainder[:FRAME_BYTES_24K]
            self._append_exact_frame(chunk, generation_id=generation_id)
            added += 1
        if added > 0:
            self._wake.set()
        return added

    def set_generation_hold_hint(
        self,
        *,
        generation_id: int,
        buffer_frames: int,
        hold_seconds: float,
    ) -> None:
        """Override vocoder jitter cushion for generation_id based on reply length or model RTF."""
        if self._closed or generation_id < self._min_generation_id:
            return
        self._gen_hold_hints[generation_id] = (
            max(0, int(buffer_frames)),
            max(0.0, float(hold_seconds)),
        )

    def flush_generation_tail(self, *, generation_id: int) -> int:
        """Zero-pad any sub-20ms trailing PCM for generation_id and release jitter holdoff."""
        if self._closed or generation_id < self._min_generation_id:
            return 0
        added = 0
        if self._remainder_gen == generation_id and self._pcm_remainder:
            even_len = len(self._pcm_remainder) - (len(self._pcm_remainder) % 2)
            if even_len > 0:
                padded = bytes(self._pcm_remainder[:even_len]) + b"\x00" * (
                    FRAME_BYTES_24K - even_len
                )
                self._append_exact_frame(padded, generation_id=generation_id)
                added = 1
            self._pcm_remainder.clear()
        self._completed_generations.add(generation_id)
        self._wake.set()
        return added

    def mark_generation_eof(self, *, generation_id: int) -> None:
        if self._closed or generation_id < self._min_generation_id:
            return
        self.flush_generation_tail(generation_id=generation_id)
        self._frames.append(_QueuedAudioFrame(generation_id=generation_id, pcm=b"", is_eof=True))
        self._wake.set()

    def flush_stale(self, *, min_generation_id: int) -> int:
        """Immediately purge frames older than min_generation_id without closing the active track."""
        self._min_generation_id = max(self._min_generation_id, int(min_generation_id))
        if self._remainder_gen < self._min_generation_id:
            self._pcm_remainder.clear()
            self._remainder_gen = -1
        self._completed_generations = {
            g for g in self._completed_generations if g >= self._min_generation_id
        }
        self._gen_hold_hints = {
            g: v for g, v in self._gen_hold_hints.items() if g >= self._min_generation_id
        }
        kept: deque[_QueuedAudioFrame] = deque()
        dropped = 0
        for item in self._frames:
            if item.generation_id >= self._min_generation_id:
                kept.append(item)
            else:
                dropped += 1
        self._frames = kept
        if not self._frames:
            self._burst_first_queued_at = None
        self._wake.set()
        return dropped

    def close(self) -> None:
        self._closed = True
        self._frames.clear()
        self._pcm_remainder.clear()
        self._completed_generations.clear()
        self._burst_first_queued_at = None
        self._delayed_render.clear()
        self._abort_stream_epoch += 1
        self._wake.set()

    async def pop_next_frame_for_test(self) -> bytes | None:
        while self._frames:
            item = self._frames.popleft()
            if item.generation_id < self._min_generation_id or item.is_eof:
                continue
            if self._aec is not None:
                await self._aec.observe_render(item.pcm, sample_rate=OUTPUT_SAMPLE_RATE)
            return item.pcm
        return None

    async def _flush_due_render_reference(self, now: float) -> None:
        if self._aec is None:
            self._delayed_render.clear()
            return
        while self._delayed_render and self._delayed_render[0][0] <= now:
            _, due_pcm = self._delayed_render.popleft()
            await self._aec.observe_render(due_pcm, sample_rate=OUTPUT_SAMPLE_RATE)

    def _claim_reader_epoch(self) -> int:
        self._reader_epoch += 1
        self.reader_active = True
        self.last_yield_at = time.monotonic()
        return self._reader_epoch

    def iter_pcm24k_frames(
        self,
        *,
        pace_output: bool | None = None,
    ) -> AsyncIterator[bytes]:
        should_pace = self._pace_realtime if pace_output is None else bool(pace_output)
        my_reader = self._claim_reader_epoch()
        stream_epoch = self._abort_stream_epoch

        async def _generate() -> AsyncIterator[bytes]:
            silence_frame = b"\x00" * FRAME_BYTES_24K
            wakeup_frame = comfort_wakeup_frame(frame_bytes=FRAME_BYTES_24K, peak=36)
            try:
                t0 = time.monotonic()
                frames_sent = 0
                preroll_remaining = round(
                    self._initial_silence_preroll_seconds / FRAME_DURATION_SECONDS
                )
                max_ready_wait_frames = max(
                    1, round(self._talk_ready_max_wait_seconds / FRAME_DURATION_SECONDS)
                )
                ready_wait_frames = 0
                needs_post_ready_settle = not self._talk_ready.is_set()
                silent_run_frames = 0
                burst_preroll_remaining = 0
                draining_burst = False

                while (
                    not self._closed
                    and self._abort_stream_epoch == stream_epoch
                    and self._reader_epoch == my_reader
                ):
                    now_loop = time.monotonic()
                    await self._flush_due_render_reference(now_loop)
                    if not self._talk_ready.is_set() and ready_wait_frames < max_ready_wait_frames:
                        ready_wait_frames += 1
                        out_pcm = silence_frame
                    elif needs_post_ready_settle:
                        needs_post_ready_settle = False
                        preroll_remaining = max(preroll_remaining, self._post_ready_settle_frames)
                        if preroll_remaining > 0:
                            preroll_remaining -= 1
                            out_pcm = wakeup_frame
                        else:
                            continue
                    elif preroll_remaining > 0:
                        preroll_remaining -= 1
                        out_pcm = wakeup_frame
                    elif burst_preroll_remaining > 0:
                        burst_preroll_remaining -= 1
                        out_pcm = wakeup_frame
                    elif not self._frames:
                        draining_burst = False
                        self._burst_first_queued_at = None
                        if self._keepalive_silence:
                            out_pcm = silence_frame
                            silent_run_frames += 1
                        else:
                            self._wake.clear()
                            if (
                                self._closed
                                or self._abort_stream_epoch != stream_epoch
                                or self._reader_epoch != my_reader
                            ):
                                break
                            with contextlib.suppress(TimeoutError):
                                await asyncio.wait_for(self._wake.wait(), timeout=0.25)
                            continue
                    else:
                        head_gen = self._frames[0].generation_id
                        if head_gen < self._min_generation_id:
                            self._frames.popleft()
                            continue
                        req_frames, req_hold_s = self._gen_hold_hints.get(
                            head_gen,
                            (self._jitter_buffer_frames, self._jitter_max_hold_seconds),
                        )
                        needs_wake_preroll = (
                            self._burst_preroll_frames > 0
                            and silent_run_frames >= BURST_PREROLL_IDLE_FRAMES
                        )
                        effective_hold_s = (
                            max(
                                0.0,
                                req_hold_s - self._burst_preroll_frames * FRAME_DURATION_SECONDS,
                            )
                            if (needs_wake_preroll and req_hold_s > 0.0)
                            else req_hold_s
                        )
                        hold_elapsed = (
                            (now_loop - self._burst_first_queued_at)
                            if (self._pace_realtime and self._burst_first_queued_at is not None)
                            else 0.0
                        )
                        jitter_ready = (
                            draining_burst
                            or req_frames <= 0
                            or self.queued_frames >= req_frames
                            or head_gen in self._completed_generations
                            or (
                                self._pace_realtime
                                and req_hold_s > 0.0
                                and hold_elapsed >= effective_hold_s
                            )
                        )
                        if not jitter_ready:
                            if self._keepalive_silence:
                                out_pcm = silence_frame
                                silent_run_frames += 1
                            else:
                                self._wake.clear()
                                with contextlib.suppress(TimeoutError):
                                    await asyncio.wait_for(self._wake.wait(), timeout=0.05)
                                continue
                        elif (
                            self._burst_preroll_frames > 0
                            and silent_run_frames >= BURST_PREROLL_IDLE_FRAMES
                        ):
                            silent_run_frames = 0
                            burst_preroll_remaining = self._burst_preroll_frames - 1
                            out_pcm = wakeup_frame
                        else:
                            item = self._frames.popleft()
                            if item.generation_id < self._min_generation_id:
                                continue
                            if item.is_eof:
                                break
                            draining_burst = True
                            silent_run_frames = 0
                            out_pcm = item.pcm
                            now_render = time.monotonic()
                            self.last_speech_frame_at = now_render
                            self.last_speech_rms = pcm16_rms(out_pcm)
                            if self._on_speech_frame_rendered is not None:
                                self._on_speech_frame_rendered(self.last_speech_rms)

                    now_yield = time.monotonic()
                    if self._aec is not None:
                        if self._aec_render_lead_s <= 0.0:
                            await self._aec.observe_render(out_pcm, sample_rate=OUTPUT_SAMPLE_RATE)
                        else:
                            self._delayed_render.append(
                                (now_yield + self._aec_render_lead_s, out_pcm)
                            )
                    self.last_yield_at = now_yield
                    yield out_pcm
                    frames_sent += 1
                    if should_pace:
                        now = time.monotonic()
                        target_time = t0 + frames_sent * FRAME_DURATION_SECONDS
                        if target_time < now - FRAME_DURATION_SECONDS:
                            t0 = now
                            frames_sent = 1
                            target_time = t0 + FRAME_DURATION_SECONDS
                        delay = target_time - now
                        if delay > 0:
                            await asyncio.sleep(delay)
            finally:
                if self._reader_epoch == my_reader:
                    self.reader_active = False

        return _generate()
