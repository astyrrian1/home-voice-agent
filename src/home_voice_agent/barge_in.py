from __future__ import annotations

import struct
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from .aec import AecCaptureFrame
from .vad import SpeechProbabilityGate

SAMPLE_RATE_16K = 16000
BYTES_PER_MS_16K = (SAMPLE_RATE_16K * 2) // 1000  # 32 bytes/ms


@dataclass(frozen=True)
class CompletedVisitorTurn:
    pcm16_16k: bytes
    duration_ms: int
    barge_in: bool
    generation_id: int


def zero_crossing_rate_hz(pcm16: bytes, sample_rate: int = SAMPLE_RATE_16K) -> float:
    """Estimate dominant frequency via zero-crossing rate to reject <150 Hz engine rumble."""
    even = len(pcm16) - (len(pcm16) % 2)
    if even < 4:
        return 0.0
    samples = [s for (s,) in struct.iter_unpack("<h", pcm16[:even])]
    crossings = 0
    prev = samples[0]
    for cur in samples[1:]:
        if (prev < 0 <= cur) or (prev > 0 >= cur):
            crossings += 1
        prev = cur
    return (crossings * sample_rate) / (2.0 * len(samples))


class FullDuplexBargeInController:
    """Full-duplex VAD (optional Silero v5 wind gate), barge-in canceller, and acoustic turn endpointing."""

    def __init__(
        self,
        *,
        pre_roll_ms: int = 300,
        onset_confirm_ms: int = 320,
        idle_onset_confirm_ms: int = 120,
        onset_gap_tolerance_ms: int = 80,
        end_silence_ms: int = 470,
        max_turn_ms: int = 15000,
        min_speech_rms: int = 340,
        barge_in_min_rms: int = 2200,
        render_echo_rms_ratio: float = 0.48,
        high_echo_veto_likelihood: float = 0.35,
        elevated_echo_likelihood: float = 0.22,
        min_speech_zcr_hz: float = 150.0,
        max_speech_zcr_hz: float = 6800.0,
        silero_vad: SpeechProbabilityGate | None = None,
        silero_vad_threshold: float = 0.45,
        half_duplex_mode: bool = False,
        on_barge_in: Callable[[int], None] | None = None,
        on_external_cancel: Callable[[int], None] | None = None,
    ) -> None:
        self.pre_roll_ms = max(40, int(pre_roll_ms))
        self.onset_confirm_ms = max(40, int(onset_confirm_ms))
        self.idle_onset_confirm_ms = max(40, int(idle_onset_confirm_ms))
        self.onset_gap_tolerance_ms = max(0, int(onset_gap_tolerance_ms))
        self.end_silence_ms = max(120, int(end_silence_ms))
        self.max_turn_ms = max(1000, int(max_turn_ms))
        self.min_speech_rms = int(min_speech_rms)
        self.barge_in_min_rms = int(barge_in_min_rms)
        self.render_echo_rms_ratio = max(0.0, float(render_echo_rms_ratio))
        self.high_echo_veto_likelihood = float(high_echo_veto_likelihood)
        self.elevated_echo_likelihood = float(elevated_echo_likelihood)
        self.min_speech_zcr_hz = float(min_speech_zcr_hz)
        self.max_speech_zcr_hz = float(max_speech_zcr_hz)
        self._silero_vad = silero_vad
        self.silero_vad_threshold = float(silero_vad_threshold)
        self.half_duplex_mode = bool(half_duplex_mode)
        self._on_barge_in = on_barge_in
        self._on_external_cancel = on_external_cancel

        self.generation_id: int = 0
        self.speaking_active: bool = False
        self.echo_window_active: bool = False
        self._recent_render_rms: float = 0.0
        self._noise_floor_rms: float = 90.0

        self._pre_roll: deque[tuple[bytes, int]] = deque()
        self._pre_roll_total_ms: int = 0

        self._pending_frames: list[tuple[bytes, int]] = []
        self._pending_speech_ms: int = 0
        self._pending_gap_ms: int = 0

        self._utterance_open: bool = False
        self._utterance_barge_in: bool = False
        self._utterance_buf = bytearray()
        self._utterance_ms: int = 0
        self._utterance_speech_ms: int = 0
        self._utterance_epoch: int = 0
        self._silence_ms: int = 0

    @property
    def utterance_open(self) -> bool:
        return self._utterance_open

    @property
    def utterance_epoch(self) -> int:
        return self._utterance_epoch

    @property
    def utterance_speech_ms(self) -> int:
        return self._utterance_speech_ms

    @property
    def trailing_silence_ms(self) -> int:
        return self._silence_ms

    def snapshot_utterance_pcm(self) -> tuple[int, bytes, int, int]:
        """Return (epoch, pcm16_16k, speech_ms, trailing_silence_ms) for speculative EOU peek."""
        return (
            self._utterance_epoch,
            bytes(self._utterance_buf),
            self._utterance_speech_ms,
            self._silence_ms,
        )

    def commit_utterance_early(
        self,
        *,
        expected_epoch: int,
        expected_speech_ms: int,
    ) -> CompletedVisitorTurn | None:
        """Finalize the open utterance early iff no new speech arrived since the peek snapshot."""
        if (
            not self._utterance_open
            or self._utterance_epoch != expected_epoch
            or self._utterance_speech_ms != expected_speech_ms
            or self._silence_ms <= 0
        ):
            return None
        return self._finalize_utterance(had_trailing_silence=True)

    def begin_assistant_turn(self, *, echo_active: bool = True) -> int:
        self.generation_id += 1
        self.speaking_active = True
        self.echo_window_active = echo_active
        return self.generation_id

    def set_echo_window_active(self, active: bool, *, render_rms: float | None = None) -> None:
        self.echo_window_active = bool(active)
        if not active:
            self._recent_render_rms = 0.0
        elif render_rms is not None:
            val = max(0.0, float(render_rms))
            self._recent_render_rms = max(val, self._recent_render_rms * 0.88)

    def decay_render_echo(self, factor: float = 0.80) -> None:
        """Decay render-envelope echo floor during post-playback silence tail."""
        self._recent_render_rms *= max(0.0, min(1.0, float(factor)))
        if self._recent_render_rms < 10.0:
            self._recent_render_rms = 0.0

    def finish_assistant_playback(self) -> None:
        had_echo = self.echo_window_active
        self.speaking_active = False
        self.echo_window_active = False
        self._recent_render_rms = 0.0
        if had_echo and not self._utterance_open:
            self._pending_frames.clear()
            self._pending_speech_ms = 0
            self._pending_gap_ms = 0
            self._pre_roll.clear()
            self._pre_roll_total_ms = 0
            if self._silero_vad is not None:
                self._silero_vad.reset()
            if self.pre_roll_ms > 0:
                sil_ms = 40
                sil_pcm = b"\x00" * (sil_ms * BYTES_PER_MS_16K)
                while self._pre_roll_total_ms < self.pre_roll_ms:
                    self._push_preroll(sil_pcm, sil_ms)

    def cancel_active_generation(self) -> int:
        """Explicit external interrupt (physical button press, owner action, or door open)."""
        self.generation_id += 1
        self.speaking_active = False
        self.echo_window_active = False
        self._recent_render_rms = 0.0
        self._reset_utterance()
        if self._on_external_cancel is not None:
            self._on_external_cancel(self.generation_id)
        elif self._on_barge_in is not None:
            self._on_barge_in(self.generation_id)
        return self.generation_id

    def process_frame(self, frame: AecCaptureFrame) -> CompletedVisitorTurn | None:
        pcm = frame.pcm16_16k
        if not pcm:
            return None
        if self.half_duplex_mode and (self.speaking_active or self.echo_window_active):
            self._pending_frames.clear()
            self._pending_speech_ms = 0
            self._pending_gap_ms = 0
            return None
        frame_ms = max(10, len(pcm) // BYTES_PER_MS_16K)
        is_speech = self._is_human_speech(frame)

        if not self._utterance_open:
            required_onset_ms = (
                self.onset_confirm_ms
                if self.echo_window_active
                else min(self.onset_confirm_ms, self.idle_onset_confirm_ms)
            )
            if is_speech:
                self._pending_frames.append((pcm, frame_ms))
                self._pending_speech_ms += frame_ms
                self._pending_gap_ms = 0
                if self._pending_speech_ms >= required_onset_ms:
                    self._open_utterance_from_pending()
            elif (
                self._pending_speech_ms > 0
                and (self._pending_gap_ms + frame_ms) <= self.onset_gap_tolerance_ms
            ):
                self._pending_frames.append((pcm, frame_ms))
                self._pending_gap_ms += frame_ms
            else:
                for p_pcm, p_ms in self._pending_frames:
                    self._push_preroll(p_pcm, p_ms)
                self._pending_frames.clear()
                self._pending_speech_ms = 0
                self._pending_gap_ms = 0
                self._push_preroll(pcm, frame_ms)
                if not self.echo_window_active and not frame.suppressed:
                    self._noise_floor_rms = 0.94 * self._noise_floor_rms + 0.06 * min(
                        float(frame.output_rms), 2500.0
                    )
            return None

        self._utterance_buf.extend(pcm)
        self._utterance_ms += frame_ms
        if is_speech:
            self._utterance_speech_ms += frame_ms
            self._silence_ms = 0
        else:
            self._silence_ms += frame_ms

        if self._silence_ms >= self.end_silence_ms or self._utterance_ms >= self.max_turn_ms:
            return self._finalize_utterance(
                had_trailing_silence=self._silence_ms >= self.end_silence_ms
            )
        return None

    def _finalize_utterance(self, *, had_trailing_silence: bool) -> CompletedVisitorTurn:
        raw_turn_bytes = bytes(self._utterance_buf)
        turn = CompletedVisitorTurn(
            pcm16_16k=raw_turn_bytes,
            duration_ms=self._utterance_ms,
            barge_in=self._utterance_barge_in,
            generation_id=self.generation_id,
        )
        self._reset_utterance()
        if had_trailing_silence and self.pre_roll_ms > 0:
            keep_bytes = min(len(raw_turn_bytes), self.pre_roll_ms * BYTES_PER_MS_16K)
            keep_bytes -= keep_bytes % 2
            if keep_bytes >= 640:
                self._push_preroll(
                    raw_turn_bytes[-keep_bytes:],
                    keep_bytes // BYTES_PER_MS_16K,
                )
        return turn

    def _is_human_speech(self, frame: AecCaptureFrame) -> bool:
        if self._silero_vad is not None:
            silero_prob = self._silero_vad.speech_probability(frame.pcm16_16k)
        else:
            silero_prob = 1.0

        if (
            self.echo_window_active
            and frame.residual_echo_likelihood >= self.high_echo_veto_likelihood
        ):
            return False

        zcr = zero_crossing_rate_hz(frame.pcm16_16k)
        in_speech_band = self.min_speech_zcr_hz <= zcr <= self.max_speech_zcr_hz
        if not in_speech_band:
            return False

        if silero_prob < self.silero_vad_threshold:
            return False

        dynamic_floor = min(1100.0, max(float(self.min_speech_rms), self._noise_floor_rms * 1.8))
        if self.echo_window_active:
            render_floor = self._recent_render_rms * self.render_echo_rms_ratio
            barge_floor = max(float(self.barge_in_min_rms), dynamic_floor, render_floor)
            if frame.residual_echo_likelihood >= self.elevated_echo_likelihood:
                barge_floor *= 1.6
            return frame.voice_detected and frame.output_rms >= barge_floor

        if frame.suppressed and not frame.voice_detected:
            return False
        return frame.voice_detected and frame.output_rms >= dynamic_floor

    def _open_utterance_from_pending(self) -> None:
        was_speaking = self.speaking_active
        if was_speaking:
            self.generation_id += 1
            self.speaking_active = False
            self.echo_window_active = False
            self._recent_render_rms = 0.0
            if self._on_barge_in is not None:
                self._on_barge_in(self.generation_id)

        self._utterance_open = True
        self._utterance_epoch += 1
        self._utterance_barge_in = was_speaking
        self._utterance_buf.clear()
        self._utterance_ms = 0
        self._utterance_speech_ms = self._pending_speech_ms
        self._silence_ms = 0

        for pre_pcm, pre_ms in self._pre_roll:
            self._utterance_buf.extend(pre_pcm)
            self._utterance_ms += pre_ms
        self._pre_roll.clear()
        self._pre_roll_total_ms = 0

        for pend_pcm, pend_ms in self._pending_frames:
            self._utterance_buf.extend(pend_pcm)
            self._utterance_ms += pend_ms
        self._pending_frames.clear()
        self._pending_speech_ms = 0
        self._pending_gap_ms = 0

    def _push_preroll(self, pcm: bytes, frame_ms: int) -> None:
        self._pre_roll.append((pcm, frame_ms))
        self._pre_roll_total_ms += frame_ms
        while (
            len(self._pre_roll) > 1
            and (self._pre_roll_total_ms - self._pre_roll[0][1]) >= self.pre_roll_ms
        ):
            _, dropped_ms = self._pre_roll.popleft()
            self._pre_roll_total_ms -= dropped_ms

    def _reset_utterance(self) -> None:
        self._utterance_open = False
        self._utterance_epoch += 1
        self._utterance_barge_in = False
        self._utterance_buf.clear()
        self._utterance_ms = 0
        self._utterance_speech_ms = 0
        self._silence_ms = 0
        self._pending_frames.clear()
        self._pending_speech_ms = 0
        self._pending_gap_ms = 0
