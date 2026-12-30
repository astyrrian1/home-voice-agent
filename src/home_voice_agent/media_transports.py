"""Pluggable MediaTransport adapters decoupling home-voice-agent from go2rtc."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import wave
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import httpx

from .dsp import CAPTURE_CHUNK_BYTES_16K, OUTPUT_SAMPLE_RATE, pcm16_rms
from .metrics import AgentMetrics
from .ports import MediaTransport
from .speaker_queue import DoorbellSpeakerQueue
from .webrtc_transport import iter_pyav_audio_pcm16_16k

if TYPE_CHECKING:
    from .settings import Settings
    from .zones import VoiceZoneConfig

LOGGER = logging.getLogger(__name__)

_JPEG_MAGIC = b"\xff\xd8\xff"
_SILENCE_RMS_THRESHOLD = 60.0  # Above comfort_wakeup_frame(peak=36) RMS (~21.2)
_SILENCE_FLUSH_FRAMES = 10  # 10 * 20 ms = 200 ms silence triggers WAV flush
_MAX_UTTERANCE_BYTES = 60 * OUTPUT_SAMPLE_RATE * 2  # 60 s mono PCM16 @ 24 kHz


def _is_valid_http_url(raw_url: str) -> bool:
    clean = raw_url.strip()
    if not clean:
        return False
    parsed = urlparse(clean)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _same_origin(url_a: str, url_b: str) -> bool:
    if not _is_valid_http_url(url_a) or not _is_valid_http_url(url_b):
        return False
    pa, pb = urlparse(url_a.strip()), urlparse(url_b.strip())
    return (pa.scheme.lower(), pa.netloc.lower()) == (pb.scheme.lower(), pb.netloc.lower())


def _pcm24k_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(OUTPUT_SAMPLE_RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


def _consume_task_exc(done_task: asyncio.Task[None]) -> None:
    if not done_task.cancelled():
        with contextlib.suppress(BaseException):
            _ = done_task.exception()


async def fetch_http_jpeg(
    client: httpx.AsyncClient,
    url: str,
    *,
    token: str = "",
    timeout_seconds: float = 2.0,
) -> bytes | None:
    """Fetch a JPEG from an HTTP(S) URL, verifying scheme and JPEG magic bytes."""
    if not _is_valid_http_url(url):
        if url.strip():
            LOGGER.warning("Rejected non-http(s) snapshot_url")
        return None
    headers: dict[str, str] = {}
    clean_tok = token.strip()
    if clean_tok:
        headers["Authorization"] = f"Bearer {clean_tok}"
    try:
        resp = await client.get(
            url.strip(),
            headers=headers,
            timeout=max(0.2, float(timeout_seconds)),
        )
        if resp.status_code == 200 and resp.content.startswith(_JPEG_MAGIC):
            return resp.content
        LOGGER.warning("Direct snapshot fetch returned HTTP %d or non-JPEG body", resp.status_code)
    except httpx.HTTPError as exc:
        LOGGER.warning("Direct snapshot fetch skipped (%s)", exc)
    return None


# Backward-compatible alias
_fetch_direct_snapshot_jpeg = fetch_http_jpeg


class DirectRtspMediaTransport:
    """Transport-neutral MediaTransport: PyAV RTSP mic, HTTP JPEG snapshot, optional WAV POST."""

    def __init__(
        self,
        *,
        zone_id: str,
        audio_input_url: str = "",
        snapshot_url: str = "",
        snapshot_auth_token: str = "",
        talk_webhook_url: str = "",
        talk_webhook_token: str = "",
        talk_webhook_timeout_seconds: float = 5.0,
        passive_mode: bool = True,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.zone_id = zone_id
        self.audio_input_url = audio_input_url.strip()
        self.snapshot_url = snapshot_url.strip()
        self.snapshot_auth_token = snapshot_auth_token.strip()
        self.talk_webhook_url = talk_webhook_url.strip()
        self.talk_webhook_token = talk_webhook_token.strip()
        self.talk_webhook_timeout_seconds = max(0.2, float(talk_webhook_timeout_seconds))
        self.passive_mode = passive_mode
        self._http_transport = http_transport
        self._client: httpx.AsyncClient | None = None
        self._drain_task: asyncio.Task[None] | None = None
        self._drain_key: tuple[str, int] | None = None
        self._drain_started: bool = False
        self._talk_drain_failed = False

    @property
    def talk_drain_connecting(self) -> bool:
        return (
            self._drain_task is not None and not self._drain_task.done() and not self._drain_started
        )

    @property
    def talk_drain_failed(self) -> bool:
        return self._talk_drain_failed

    def describe_streams(self) -> dict[str, str]:
        return {
            "transport": "rtsp_direct",
            "audio_input": "configured" if self.audio_input_url else "",
            "talk_webhook": "configured" if self.talk_webhook_url else "",
        }

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._http_transport,
                timeout=httpx.Timeout(self.talk_webhook_timeout_seconds),
            )
        return self._client

    async def _post_wav(self, *, session_id: str, pcm24k: bytes) -> None:
        if not pcm24k or not self.talk_webhook_url:
            return
        if not _is_valid_http_url(self.talk_webhook_url):
            self._talk_drain_failed = True
            LOGGER.warning("Rejected non-http(s) talk_webhook_url for zone=%s", self.zone_id)
            return
        headers = {
            "Content-Type": "audio/wav",
            "X-Zone-Id": self.zone_id,
            "X-Session-Id": session_id,
        }
        if self.talk_webhook_token:
            headers["Authorization"] = f"Bearer {self.talk_webhook_token}"
        wav_bytes = _pcm24k_to_wav(pcm24k)
        try:
            resp = await self._get_client().post(
                self.talk_webhook_url,
                content=wav_bytes,
                headers=headers,
                timeout=self.talk_webhook_timeout_seconds,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            self._talk_drain_failed = True
            LOGGER.warning(
                "talk_webhook_url POST failed for zone=%s session=%s (%s)",
                self.zone_id,
                session_id,
                exc,
            )

    async def ensure_talk_drain(
        self,
        session_id: str,
        *,
        epoch: int = 0,
        on_talk_ready: Callable[[], None] | None = None,
        speaker_queue: DoorbellSpeakerQueue | None = None,
        request_inbound_audio: bool = True,
    ) -> bool:
        del request_inbound_audio
        if self.passive_mode:
            return False
        if speaker_queue is None:
            raise ValueError("speaker_queue is required for talk drain")

        key = (session_id, int(epoch))
        if self._drain_key == key and self._drain_task is not None and not self._drain_task.done():
            if on_talk_ready is not None:
                on_talk_ready()
            return True

        await self.stop_talk_drain()
        self._talk_drain_failed = False
        self._drain_started = False
        if on_talk_ready is not None:
            on_talk_ready()

        async def _drain() -> None:
            buf = bytearray()
            silent_frames = 0
            cancelled = False

            async def _flush_buf() -> None:
                nonlocal silent_frames
                if not buf:
                    return
                payload = bytes(buf)
                buf.clear()
                silent_frames = 0
                if self.talk_webhook_url:
                    await self._post_wav(session_id=session_id, pcm24k=payload)

            try:
                self._drain_started = True
                async for frame in speaker_queue.iter_pcm24k_frames():
                    if not self.talk_webhook_url:
                        continue
                    rms = pcm16_rms(frame)
                    if rms > _SILENCE_RMS_THRESHOLD:
                        silent_frames = 0
                        if len(buf) + len(frame) > _MAX_UTTERANCE_BYTES and buf:
                            await _flush_buf()
                        if len(frame) <= _MAX_UTTERANCE_BYTES:
                            buf.extend(frame)
                    elif buf:
                        silent_frames += 1
                        if silent_frames < _SILENCE_FLUSH_FRAMES:
                            if len(buf) + len(frame) <= _MAX_UTTERANCE_BYTES:
                                buf.extend(frame)
                        else:
                            await _flush_buf()
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                # Only flush buffered audio on clean EOF; never re-POST or hang on cancel.
                if not cancelled and buf and self.talk_webhook_url:
                    await _flush_buf()

        self._drain_key = key
        task = asyncio.create_task(_drain())
        task.add_done_callback(_consume_task_exc)
        self._drain_task = task
        return True

    async def stop_talk_drain(self) -> None:
        task = self._drain_task
        self._drain_task = None
        self._drain_key = None
        self._drain_started = False
        self._talk_drain_failed = False
        if task is None:
            return
        if not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, BaseException):
                    await task
            except asyncio.CancelledError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, BaseException):
                    await task
                raise
            except Exception:
                LOGGER.debug(
                    "Drain task exited with error for zone=%s", self.zone_id, exc_info=True
                )
        elif not task.cancelled():
            with contextlib.suppress(BaseException):
                _ = task.exception()

    async def fetch_snapshot_jpeg(self, *, timeout_seconds: float = 2.0) -> bytes | None:
        if self.passive_mode or not self.snapshot_url:
            return None
        return await fetch_http_jpeg(
            self._get_client(),
            self.snapshot_url,
            token=self.snapshot_auth_token,
            timeout_seconds=timeout_seconds,
        )

    async def iter_mic_pcm16_16k(self) -> AsyncIterator[bytes]:
        if self.passive_mode or not self.audio_input_url:
            return
        async for chunk in iter_pyav_audio_pcm16_16k(
            self.audio_input_url,
            chunk_bytes=CAPTURE_CHUNK_BYTES_16K,
        ):
            yield chunk

    async def aclose(self) -> None:
        try:
            await self.stop_talk_drain()
        finally:
            if self._client is not None and not self._client.is_closed:
                await self._client.aclose()
            self._client = None


class NullMediaTransport:
    """Dependency-free MediaTransport for API/headless testing or virtual zones."""

    def __init__(
        self,
        *,
        zone_id: str,
        snapshot_url: str = "",
        snapshot_auth_token: str = "",
        passive_mode: bool = True,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.zone_id = zone_id
        self.snapshot_url = snapshot_url.strip()
        self.snapshot_auth_token = snapshot_auth_token.strip()
        self.passive_mode = passive_mode
        self._http_transport = http_transport
        self._client: httpx.AsyncClient | None = None
        self._drain_task: asyncio.Task[None] | None = None

    @property
    def talk_drain_connecting(self) -> bool:
        return False

    @property
    def talk_drain_failed(self) -> bool:
        return False

    def describe_streams(self) -> dict[str, str]:
        return {"transport": "null", "zone_id": self.zone_id}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._http_transport,
                timeout=httpx.Timeout(2.0),
            )
        return self._client

    async def ensure_talk_drain(
        self,
        session_id: str,
        *,
        epoch: int = 0,
        on_talk_ready: Callable[[], None] | None = None,
        speaker_queue: DoorbellSpeakerQueue | None = None,
        request_inbound_audio: bool = True,
    ) -> bool:
        del session_id, epoch, request_inbound_audio
        if self.passive_mode:
            return False
        if on_talk_ready is not None:
            on_talk_ready()
        if speaker_queue is None:
            return True
        await self.stop_talk_drain()

        async def _discard() -> None:
            async for _ in speaker_queue.iter_pcm24k_frames():
                pass

        task = asyncio.create_task(_discard())
        task.add_done_callback(_consume_task_exc)
        self._drain_task = task
        return True

    async def stop_talk_drain(self) -> None:
        task = self._drain_task
        self._drain_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        elif not task.cancelled():
            with contextlib.suppress(BaseException):
                _ = task.exception()

    async def fetch_snapshot_jpeg(self, *, timeout_seconds: float = 2.0) -> bytes | None:
        if self.passive_mode or not self.snapshot_url:
            return None
        return await fetch_http_jpeg(
            self._get_client(),
            self.snapshot_url,
            token=self.snapshot_auth_token,
            timeout_seconds=timeout_seconds,
        )

    async def iter_mic_pcm16_16k(self) -> AsyncIterator[bytes]:
        for _ in ():
            yield b""

    async def aclose(self) -> None:
        try:
            await self.stop_talk_drain()
        finally:
            if self._client is not None and not self._client.is_closed:
                await self._client.aclose()
            self._client = None


def build_zone_transport(
    zone: VoiceZoneConfig,
    cfg: Settings,
    *,
    is_default: bool,
    http_transport: httpx.AsyncBaseTransport | None = None,
    metrics: AgentMetrics | None = None,
) -> MediaTransport:
    """Instantiate the configured MediaTransport backend for a single voice zone."""
    from .go2rtc_bridge import Go2RtcBridge

    kind = zone.media_transport or cfg.media_transport
    global_snap = cfg.snapshot_url.strip()
    snap_url = zone.snapshot_url or (global_snap if is_default else "")
    global_snap_tok = cfg.snapshot_auth_token.get_secret_value() if cfg.snapshot_auth_token else ""
    # Only attach global snapshot bearer token when URL matches global snapshot origin (or default).
    snap_tok = (
        global_snap_tok
        if (
            global_snap_tok
            and (
                not zone.snapshot_url
                or not global_snap
                or _same_origin(zone.snapshot_url, global_snap)
            )
        )
        else ""
    )
    if kind == "null":
        return NullMediaTransport(
            zone_id=zone.zone_id,
            snapshot_url=snap_url,
            snapshot_auth_token=snap_tok,
            passive_mode=cfg.passive_mode,
            http_transport=http_transport,
        )
    if kind == "rtsp_direct":
        audio_url = zone.go2rtc_rtsp_url or (cfg.audio_input_url.strip() if is_default else "")
        global_talk = cfg.media_talk_webhook_url.strip()
        talk_url = zone.talk_webhook_url or (global_talk if is_default else "")
        global_talk_tok = (
            cfg.media_talk_webhook_token.get_secret_value() if cfg.media_talk_webhook_token else ""
        )
        talk_tok = (
            global_talk_tok
            if (
                global_talk_tok
                and (
                    not zone.talk_webhook_url
                    or not global_talk
                    or _same_origin(zone.talk_webhook_url, global_talk)
                )
            )
            else ""
        )
        return DirectRtspMediaTransport(
            zone_id=zone.zone_id,
            audio_input_url=audio_url,
            snapshot_url=snap_url,
            snapshot_auth_token=snap_tok,
            talk_webhook_url=talk_url,
            talk_webhook_token=talk_tok,
            talk_webhook_timeout_seconds=cfg.media_talk_webhook_timeout_seconds,
            passive_mode=cfg.passive_mode,
            http_transport=http_transport,
        )
    return Go2RtcBridge(
        go2rtc_base_url=cfg.go2rtc_base_url,
        rtsp_url=zone.go2rtc_rtsp_url or (cfg.go2rtc_rtsp_url if is_default else ""),
        mic_stream=(cfg.go2rtc_mic_stream if is_default else ""),
        snapshot_stream=zone.go2rtc_snapshot_stream
        or (cfg.go2rtc_snapshot_stream if is_default else ""),
        snapshot_url=snap_url,
        snapshot_auth_token=snap_tok,
        snapshot_max_width=cfg.snapshot_max_width,
        talk_stream=zone.go2rtc_talk_stream or (cfg.go2rtc_talk_stream if is_default else ""),
        passive_mode=cfg.passive_mode,
        http_transport=http_transport,
        metrics=metrics,
    )
