from __future__ import annotations

import math
import struct
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from home_voice_agent.prompts import clear_prompt_catalog_cache

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


class FakeRtcPeer:
    """In-memory outbound WebRTC peer double for offline session/orchestrator tests."""

    def __init__(self, **_kw: Any) -> None:
        self.has_inbound_audio = False
        self._healthy = False

    @property
    def is_healthy(self) -> bool:
        return self._healthy

    async def start(self, _client: httpx.AsyncClient) -> None:
        self._healthy = True

    async def iter_inbound_pcm16_16k(self) -> AsyncIterator[bytes]:
        if False:
            yield b""

    async def aclose(self) -> None:
        self._healthy = False


def sine_pcm16(freq_hz: float, sample_rate: int, duration_ms: int, amplitude: int = 6000) -> bytes:
    """Synthesize deterministic 16-bit signed little-endian mono PCM sine wave bytes."""
    count = sample_rate * duration_ms // 1000
    return b"".join(
        struct.pack("<h", round(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)))
        for i in range(count)
    )


@pytest.fixture(autouse=True)
def _hermetic_local_prompts_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Isolate unit tests from any developer-local gitignored prompts/local/ fragments."""
    empty_local = tmp_path_factory.mktemp("empty_local_prompts")
    monkeypatch.setenv("LOCAL_PROMPTS_DIR", str(empty_local))
    clear_prompt_catalog_cache()
    yield
    clear_prompt_catalog_cache()


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    skipped = terminalreporter.stats.get("skipped", [])
    if skipped:
        raise pytest.UsageError(
            f"Skipped tests are forbidden in home-voice-agent ({len(skipped)} skipped)."
        )
