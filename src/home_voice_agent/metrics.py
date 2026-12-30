from __future__ import annotations

from dataclasses import dataclass, field

_STT_BUCKETS = (0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
_TTFT_BUCKETS = (0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0)
_FIRST_AUDIO_BUCKETS = (0.15, 0.25, 0.4, 0.6, 0.85, 1.2, 2.0, 3.5)


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


@dataclass
class _LatencyHistogram:
    buckets: tuple[float, ...]
    counts: list[int] = field(default_factory=list)
    sum_seconds: float = 0.0
    total_count: int = 0

    def __post_init__(self) -> None:
        if not self.counts:
            self.counts = [0] * (len(self.buckets) + 1)

    def observe(self, value: float) -> None:
        sample = max(0.0, float(value))
        self.sum_seconds += sample
        self.total_count += 1
        for idx, upper in enumerate(self.buckets):
            if sample <= upper:
                self.counts[idx] += 1
        self.counts[-1] += 1

    def render(self, name: str, help_text: str) -> list[str]:
        lines = [
            f"# HELP {name} {help_text}",
            f"# TYPE {name} histogram",
        ]
        for upper, count in zip(self.buckets, self.counts[:-1], strict=True):
            lines.append(f'{name}_bucket{{le="{upper:g}"}} {count}')
        lines.append(f'{name}_bucket{{le="+Inf"}} {self.counts[-1]}')
        lines.append(f"{name}_sum {self.sum_seconds:.6f}")
        lines.append(f"{name}_count {self.total_count}")
        return lines


@dataclass
class AgentMetrics:
    """Prometheus 0.0.4 exposition state (gauges, counters, and latency histograms)."""

    ready: bool = False
    passive_mode: bool = True
    sessions_total: int = 0
    active_sessions: int = 0
    barge_ins_total: int = 0
    notifications_sent_total: int = 0
    webrtc_dial_failures_total: int = 0
    ha_notify_failures_total: dict[str, int] = field(default_factory=dict)
    last_aec_erle_db: float = 0.0
    last_aec_delay_ms: int = 0
    last_aec_divergent_filter_fraction: float = 0.0
    last_stt_latency_seconds: float = 0.0
    last_llm_ttft_seconds: float = 0.0
    last_turn_first_audio_seconds: float = 0.0
    stt_latency_hist: _LatencyHistogram = field(
        default_factory=lambda: _LatencyHistogram(_STT_BUCKETS)
    )
    turn_ttft_hist: _LatencyHistogram = field(
        default_factory=lambda: _LatencyHistogram(_TTFT_BUCKETS)
    )
    turn_first_audio_hist: _LatencyHistogram = field(
        default_factory=lambda: _LatencyHistogram(_FIRST_AUDIO_BUCKETS)
    )

    def observe_stt_latency(self, seconds: float) -> None:
        self.last_stt_latency_seconds = max(0.0, float(seconds))
        self.stt_latency_hist.observe(self.last_stt_latency_seconds)

    def observe_llm_ttft(self, seconds: float) -> None:
        self.last_llm_ttft_seconds = max(0.0, float(seconds))
        self.turn_ttft_hist.observe(self.last_llm_ttft_seconds)

    def observe_turn_first_audio(self, seconds: float) -> None:
        self.last_turn_first_audio_seconds = max(0.0, float(seconds))
        self.turn_first_audio_hist.observe(self.last_turn_first_audio_seconds)

    def record_ha_notify_failure(self, service: str) -> None:
        key = service.strip() or "unknown"
        self.ha_notify_failures_total[key] = self.ha_notify_failures_total.get(key, 0) + 1

    def render_prometheus(self) -> str:
        lines = [
            "# HELP home_voice_agent_ready Fail-closed Loom + WebRTC AEC readiness state.",
            "# TYPE home_voice_agent_ready gauge",
            f"home_voice_agent_ready {1 if self.ready else 0}",
            "# HELP home_voice_agent_passive_mode 1 when passive candidate mode blocks external subscriptions/effects.",
            "# TYPE home_voice_agent_passive_mode gauge",
            f"home_voice_agent_passive_mode {1 if self.passive_mode else 0}",
            "# HELP home_voice_agent_sessions_total Total doorbell voice sessions started.",
            "# TYPE home_voice_agent_sessions_total counter",
            f"home_voice_agent_sessions_total {self.sessions_total}",
            "# HELP home_voice_agent_active_sessions Currently active doorbell voice sessions.",
            "# TYPE home_voice_agent_active_sessions gauge",
            f"home_voice_agent_active_sessions {self.active_sessions}",
            "# HELP home_voice_agent_barge_ins_total Total full-duplex visitor barge-in interruptions.",
            "# TYPE home_voice_agent_barge_ins_total counter",
            f"home_voice_agent_barge_ins_total {self.barge_ins_total}",
            "# HELP home_voice_agent_notifications_sent_total Total household visitor summaries sent.",
            "# TYPE home_voice_agent_notifications_sent_total counter",
            f"home_voice_agent_notifications_sent_total {self.notifications_sent_total}",
            "# HELP home_voice_agent_webrtc_dial_failures_total Failed outbound WebRTC negotiations.",
            "# TYPE home_voice_agent_webrtc_dial_failures_total counter",
            f"home_voice_agent_webrtc_dial_failures_total {self.webrtc_dial_failures_total}",
            "# HELP home_voice_agent_ha_notify_failures_total Failed Home Assistant notification calls.",
            "# TYPE home_voice_agent_ha_notify_failures_total counter",
        ]
        for service, count in sorted(self.ha_notify_failures_total.items()):
            esc = _escape_prom_label(service)
            lines.append(f'home_voice_agent_ha_notify_failures_total{{service="{esc}"}} {count}')
        lines.extend(
            [
                "# HELP home_voice_agent_aec_erle_db Latest WebRTC APM Echo Return Loss Enhancement in dB.",
                "# TYPE home_voice_agent_aec_erle_db gauge",
                f"home_voice_agent_aec_erle_db {self.last_aec_erle_db:.3f}",
                "# HELP home_voice_agent_aec_delay_ms Latest WebRTC APM estimated echo delay in ms.",
                "# TYPE home_voice_agent_aec_delay_ms gauge",
                f"home_voice_agent_aec_delay_ms {self.last_aec_delay_ms}",
                "# HELP home_voice_agent_aec_divergent_filter_fraction Latest WebRTC APM divergent filter fraction.",
                "# TYPE home_voice_agent_aec_divergent_filter_fraction gauge",
                f"home_voice_agent_aec_divergent_filter_fraction {self.last_aec_divergent_filter_fraction:.4f}",
            ]
        )
        lines.extend(
            self.stt_latency_hist.render(
                "home_voice_agent_stt_latency_seconds",
                "Loom STT wall latency in seconds.",
            )
        )
        lines.extend(
            self.turn_ttft_hist.render(
                "home_voice_agent_turn_ttft_seconds",
                "Loom LLM time-to-first-token in seconds.",
            )
        )
        lines.extend(
            self.turn_first_audio_hist.render(
                "home_voice_agent_turn_first_audio_seconds",
                "End-of-speech to first TTS audio latency in seconds.",
            )
        )
        return "\n".join(lines) + "\n"
