from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from .dsp import CAPTURE_CHUNK_BYTES_16K, normalize_go2rtc_audio_rtsp_url
from .media_transports import fetch_http_jpeg
from .metrics import AgentMetrics
from .speaker_queue import DoorbellSpeakerQueue
from .webrtc_transport import (
    Go2RtcWebRtcSession,
    WebRtcTransportError,
    extract_go2rtc_stream_name,
    iter_pyav_audio_pcm16_16k,
)

LOGGER = logging.getLogger(__name__)


class Go2RtcBridge:
    """Outbound WebRTC (/api/webrtc) + in-process PyAV audio bridge to go2rtc (zero ffmpeg, zero inbound WAV)."""

    def __init__(
        self,
        *,
        go2rtc_base_url: str,
        rtsp_url: str,
        talk_stream: str,
        mic_stream: str = "",
        snapshot_stream: str = "",
        snapshot_url: str = "",
        snapshot_auth_token: str = "",
        snapshot_max_width: int = 1024,
        webrtc_connect_timeout_seconds: float = 3.5,
        passive_mode: bool = True,
        http_transport: httpx.AsyncBaseTransport | None = None,
        webrtc_session_factory: Callable[..., Any] | None = None,
        metrics: AgentMetrics | None = None,
    ) -> None:
        self.go2rtc_base_url = go2rtc_base_url.rstrip("/")
        self.rtsp_url = normalize_go2rtc_audio_rtsp_url(rtsp_url)
        self.talk_stream = talk_stream
        self.mic_stream = mic_stream.strip() or extract_go2rtc_stream_name(
            self.rtsp_url,
            go2rtc_base_url=self.go2rtc_base_url,
        )
        self.snapshot_stream = snapshot_stream.strip() or self.mic_stream
        self.snapshot_url = snapshot_url.strip()
        self.snapshot_auth_token = snapshot_auth_token.strip()
        self.snapshot_max_width = max(0, int(snapshot_max_width))
        self.webrtc_connect_timeout_seconds = max(0.2, float(webrtc_connect_timeout_seconds))
        self.passive_mode = passive_mode
        self._http_transport = http_transport
        self._webrtc_session_factory = webrtc_session_factory or Go2RtcWebRtcSession
        self._metrics = metrics
        self._client: httpx.AsyncClient | None = None
        self._drain_task: asyncio.Task[None] | None = None
        self._drain_key: tuple[str, int] | None = None
        self._webrtc_talk_session: Any | None = None
        self._webrtc_mic_session: Any | None = None
        self._talk_drain_failed = False

    @property
    def talk_drain_connecting(self) -> bool:
        return self._drain_task is not None and not self._drain_task.done()

    def describe_streams(self) -> dict[str, str]:
        return {
            "talk_stream": self.talk_stream,
            "rtsp_stream": self.rtsp_url.rsplit("/", 1)[-1],
        }

    @property
    def talk_drain_failed(self) -> bool:
        if self._talk_drain_failed:
            return True
        if (
            self._drain_task is not None
            and self._drain_task.done()
            and not self._drain_task.cancelled()
        ):
            if self._drain_task.exception() is not None:
                return True
            if self._webrtc_talk_session is None or not self._webrtc_talk_session.is_healthy:
                return True
        return False

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._http_transport,
                timeout=httpx.Timeout(connect=2.0, write=2.0, pool=2.0, read=None),
            )
        return self._client

    async def aclose(self) -> None:
        await self._close_webrtc_sessions()
        await self._cancel_drain_task()
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def _close_webrtc_sessions(self) -> None:
        talk_sess = self._webrtc_talk_session
        mic_sess = self._webrtc_mic_session
        self._webrtc_talk_session = None
        self._webrtc_mic_session = None
        if talk_sess is not None:
            await talk_sess.aclose()
        if mic_sess is not None:
            await mic_sess.aclose()

    async def _pre_clear_talk_stream(self) -> None:
        """Clear any lingering dynamic producer on talk_stream and wait briefly for go2rtc to quiesce."""
        client = self._get_client()
        with contextlib.suppress(httpx.HTTPError, TimeoutError):
            await client.post(
                f"{self.go2rtc_base_url}/api/streams",
                params={"dst": self.talk_stream, "src": ""},
                timeout=0.45,
            )
        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline:
            try:
                resp = await client.get(
                    f"{self.go2rtc_base_url}/api/streams",
                    timeout=0.45,
                )
                resp.raise_for_status()
                payload = resp.json()
            except (httpx.HTTPError, TimeoutError, ValueError):
                return
            if not isinstance(payload, dict):
                return
            stream_info = payload.get(self.talk_stream)
            if not isinstance(stream_info, dict):
                return
            producers = stream_info.get("producers")
            prod_list = producers if isinstance(producers, list) else []
            dynamic = [
                p
                for p in prod_list
                if isinstance(p, dict)
                and str(p.get("url") or "").startswith(("http://", "https://", "ffmpeg:"))
            ]
            if not dynamic:
                return
            await asyncio.sleep(0.06)

    async def ensure_talk_drain(
        self,
        session_id: str,
        *,
        epoch: int = 0,
        on_talk_ready: Callable[[], None] | None = None,
        speaker_queue: DoorbellSpeakerQueue | None = None,
        request_inbound_audio: bool = True,
    ) -> bool:
        """Ensure go2rtc outbound WebRTC backchannel is established once per session/epoch."""
        if self.passive_mode:
            return False
        if speaker_queue is None:
            raise ValueError("speaker_queue is required for WebRTC talk drain")

        key = (session_id, int(epoch))
        if self._drain_key == key and self._drain_task is not None:
            if not self._drain_task.done():
                return True
            if (
                not self._drain_task.cancelled()
                and self._drain_task.exception() is None
                and self._webrtc_talk_session is not None
                and self._webrtc_talk_session.is_healthy
            ):
                if on_talk_ready is not None:
                    on_talk_ready()
                return True

        await self._cancel_drain_task()
        if self._webrtc_talk_session is not None:
            await self._webrtc_talk_session.aclose()
            self._webrtc_talk_session = None
        self._talk_drain_failed = False
        await self._pre_clear_talk_stream()
        if speaker_queue.is_closed:
            return False

        client = self._get_client()
        rtc_session = self._webrtc_session_factory(
            go2rtc_base_url=self.go2rtc_base_url,
            stream=self.talk_stream,
            session_id=session_id,
            speaker_queue=speaker_queue,
            request_inbound_audio=request_inbound_audio,
            connect_timeout_seconds=self.webrtc_connect_timeout_seconds,
        )
        self._webrtc_talk_session = rtc_session

        async def _dial_webrtc() -> None:
            t_dial = time.monotonic()
            try:
                await rtc_session.start(client)
            except asyncio.CancelledError:
                await rtc_session.aclose()
                if self._webrtc_talk_session is rtc_session:
                    self._webrtc_talk_session = None
                raise
            except (WebRtcTransportError, httpx.HTTPError) as exc:
                self._talk_drain_failed = True
                if self._metrics is not None:
                    self._metrics.webrtc_dial_failures_total += 1
                await rtc_session.aclose()
                if self._webrtc_talk_session is rtc_session:
                    self._webrtc_talk_session = None
                LOGGER.warning(
                    "go2rtc WebRTC backchannel dial failed on %s for %s: %s",
                    self.talk_stream,
                    session_id,
                    exc,
                )
                raise
            LOGGER.info(
                "go2rtc WebRTC backchannel ready on %s for %s in %.0fms (duplex_mic=%s)",
                self.talk_stream,
                session_id,
                (time.monotonic() - t_dial) * 1000.0,
                rtc_session.has_inbound_audio,
            )
            if on_talk_ready is not None:
                on_talk_ready()

        task = asyncio.create_task(_dial_webrtc())

        def _consume_bg_exc(done_task: asyncio.Task[None]) -> None:
            if not done_task.cancelled():
                with contextlib.suppress(BaseException):
                    _ = done_task.exception()

        task.add_done_callback(_consume_bg_exc)
        self._drain_task = task
        self._drain_key = key

        done, _ = await asyncio.wait({task}, timeout=0.08)
        if task in done:
            await task
        return True

    async def _cancel_drain_task(self) -> None:
        task = self._drain_task
        self._drain_task = None
        self._drain_key = None
        if task is None:
            return
        if not task.done():
            task.cancel()
            with contextlib.suppress(
                asyncio.CancelledError,
                httpx.HTTPError,
                WebRtcTransportError,
            ):
                await task
        elif not task.cancelled():
            with contextlib.suppress(BaseException):
                _ = task.exception()

    async def stop_talk_drain(self) -> None:
        if self.passive_mode:
            return
        self._talk_drain_failed = False
        await self._cancel_drain_task()
        await self._close_webrtc_sessions()

    async def fetch_snapshot_jpeg(self, *, timeout_seconds: float = 2.0) -> bytes | None:
        """Fetch a still JPEG from optional snapshot_url or go2rtc /api/frame.jpeg."""
        if self.passive_mode:
            return None
        client = self._get_client()
        if self.snapshot_url:
            direct = await fetch_http_jpeg(
                client,
                self.snapshot_url,
                token=self.snapshot_auth_token,
                timeout_seconds=timeout_seconds,
            )
            if direct is not None:
                return direct
        if not self.snapshot_stream:
            return None
        params: dict[str, str] = {"src": self.snapshot_stream}
        if self.snapshot_max_width > 0:
            params["width"] = str(self.snapshot_max_width)
        try:
            resp = await client.get(
                f"{self.go2rtc_base_url}/api/frame.jpeg",
                params=params,
                timeout=max(0.2, float(timeout_seconds)),
            )
            if resp.status_code == 200 and resp.content.startswith(b"\xff\xd8\xff"):
                return resp.content
            LOGGER.warning(
                "go2rtc snapshot fetch for %s returned HTTP %d",
                self.snapshot_stream,
                resp.status_code,
            )
        except httpx.HTTPError as exc:
            LOGGER.warning("go2rtc snapshot fetch skipped for %s (%s)", self.snapshot_stream, exc)
        return None

    async def iter_mic_pcm16_16k(self) -> AsyncIterator[bytes]:
        """Stream low-latency 40 ms (1280-byte) 16 kHz mono PCM16 chunks via WebRTC or in-process PyAV."""
        if self.passive_mode:
            return

        if self._drain_task is not None and not self._drain_task.done():
            wait_s = (
                self.webrtc_connect_timeout_seconds
                if (not self.mic_stream or self.mic_stream == self.talk_stream)
                else 0.05
            )
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(self._drain_task), timeout=wait_s)

        talk_sess = self._webrtc_talk_session
        if talk_sess is not None and talk_sess.is_healthy and talk_sess.has_inbound_audio:
            LOGGER.info("Using single-connection duplex WebRTC mic from %s", self.talk_stream)
            yielded_duplex = False
            async for chunk in talk_sess.iter_inbound_pcm16_16k():
                yielded_duplex = True
                yield chunk
            if yielded_duplex or self.passive_mode:
                return

        if self.mic_stream and self.mic_stream != self.talk_stream:
            mic_sess = self._webrtc_session_factory(
                go2rtc_base_url=self.go2rtc_base_url,
                stream=self.mic_stream,
                session_id=f"mic-{self.mic_stream}",
                speaker_queue=None,
                request_inbound_audio=True,
                connect_timeout_seconds=self.webrtc_connect_timeout_seconds,
            )
            self._webrtc_mic_session = mic_sess
            try:
                await mic_sess.start(self._get_client())
            except (WebRtcTransportError, httpx.HTTPError) as exc:
                if self._webrtc_mic_session is mic_sess:
                    self._webrtc_mic_session = None
                await mic_sess.aclose()
                LOGGER.info(
                    "go2rtc WebRTC mic unavailable on %s (%s); using in-process PyAV decode",
                    self.mic_stream,
                    exc,
                )
            else:
                yielded_mic = False
                try:
                    LOGGER.info("Using go2rtc WebRTC mic stream %s", self.mic_stream)
                    async for chunk in mic_sess.iter_inbound_pcm16_16k():
                        yielded_mic = True
                        yield chunk
                    if yielded_mic:
                        return
                finally:
                    if self._webrtc_mic_session is mic_sess:
                        self._webrtc_mic_session = None
                    await mic_sess.aclose()

        async for chunk in iter_pyav_audio_pcm16_16k(
            self.rtsp_url,
            chunk_bytes=CAPTURE_CHUNK_BYTES_16K,
        ):
            yield chunk
