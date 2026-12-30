from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import threading
import time
from collections.abc import AsyncIterator
from fractions import Fraction
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import av
import httpx
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av.frame import Frame

if TYPE_CHECKING:
    from .speaker_queue import DoorbellSpeakerQueue

LOGGER = logging.getLogger(__name__)

OUTPUT_SAMPLE_RATE = 24000
CAPTURE_SAMPLE_RATE = 16000
CAPTURE_CHUNK_BYTES_16K = int(CAPTURE_SAMPLE_RATE * 0.040) * 2  # 1280 bytes (40 ms)
MIN_CAPTURE_FRAME_BYTES_16K = int(CAPTURE_SAMPLE_RATE * 0.010) * 2  # 320 bytes (10 ms)
_SDP_MEDIA_SPLIT_RE = re.compile(r"\r?\nm=")


class WebRtcTransportError(RuntimeError):
    """Raised when go2rtc WebRTC signaling or ICE negotiation fails."""


def extract_go2rtc_stream_name(rtsp_url: str, *, go2rtc_base_url: str) -> str:
    """Extract the go2rtc stream name when rtsp_url targets the same go2rtc host."""
    parsed_rtsp = urlparse(rtsp_url.strip())
    parsed_base = urlparse(go2rtc_base_url.strip())
    if parsed_rtsp.scheme.lower() not in {"rtsp", "rtsps"}:
        return ""
    rtsp_host = (parsed_rtsp.hostname or "").strip().lower()
    base_host = (parsed_base.hostname or "").strip().lower()
    if not rtsp_host or not base_host or rtsp_host != base_host:
        return ""
    return parsed_rtsp.path.strip("/")


def _extract_audio_m_sections(sdp: str) -> list[str]:
    """Return each m=audio media block without trailing non-audio m= sections."""
    parts = _SDP_MEDIA_SPLIT_RE.split(sdp)
    audio_sections: list[str] = []
    for idx, part in enumerate(parts):
        candidate = part if idx == 0 else f"m={part}"
        if idx == 0:
            if candidate.startswith("m=audio "):
                audio_sections.append(candidate[len("m=audio ") :])
            continue
        if candidate.startswith("m=audio "):
            audio_sections.append(candidate[len("m=audio ") :])
    return audio_sections


def _sdp_m_section_is_active_sender(answer_sdp: str, *, m_index: int) -> bool:
    """Return True if the m=audio section at m_index in answer_sdp is actively sending RTP to us."""
    sections = _extract_audio_m_sections(answer_sdp)
    if m_index < 0 or m_index >= len(sections):
        return False
    section = sections[m_index].lstrip()
    if section.startswith("0 "):
        return False
    directions = {
        line.strip()
        for line in section.splitlines()
        if line.strip() in {"a=sendonly", "a=sendrecv", "a=recvonly", "a=inactive"}
    }
    if not directions:
        # RFC 3264 §5.1 default direction for non-zero port media is sendrecv
        return True
    return bool(directions & {"a=sendonly", "a=sendrecv"})


class SpeakerMediaTrack(MediaStreamTrack):
    """20 ms RTP-paced 24 kHz mono PCM16 outbound WebRTC track backed by DoorbellSpeakerQueue."""

    kind = "audio"

    def __init__(self, frame_iter: AsyncIterator[bytes]) -> None:
        super().__init__()
        self._frame_iter = frame_iter
        self._pts = 0
        self._started_at: float | None = None

    async def recv(self) -> Frame:
        # Pace BEFORE pulling the next frame from DoorbellSpeakerQueue so AEC render timing
        # and barge-in flush_stale() operate at the exact RTP transmission boundary.
        if self._started_at is not None:
            now = time.monotonic()
            target = self._started_at + (self._pts / float(OUTPUT_SAMPLE_RATE))
            if target < now - 0.100:
                self._started_at = now - (self._pts / float(OUTPUT_SAMPLE_RATE))
            else:
                delay = target - now
                if delay > 0:
                    await asyncio.sleep(delay)

        try:
            pcm24k = await self._frame_iter.__anext__()
        except StopAsyncIteration as exc:
            raise MediaStreamError from exc

        if self._started_at is None:
            self._started_at = time.monotonic()

        even_len = len(pcm24k) - (len(pcm24k) % 2)
        if even_len <= 0:
            raise MediaStreamError
        samples = even_len // 2

        frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
        frame.sample_rate = OUTPUT_SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = Fraction(1, OUTPUT_SAMPLE_RATE)
        frame.planes[0].update(pcm24k[:even_len])
        self._pts += samples
        return frame


class Go2RtcWebRtcSession:
    """Outbound local-LAN WebRTC session to go2rtc /api/webrtc (zero cloud STUN, zero ffmpeg)."""

    def __init__(
        self,
        *,
        go2rtc_base_url: str,
        stream: str,
        session_id: str,
        speaker_queue: DoorbellSpeakerQueue | None = None,
        request_inbound_audio: bool = True,
        connect_timeout_seconds: float = 3.5,
    ) -> None:
        self.go2rtc_base_url = go2rtc_base_url.rstrip("/")
        self.stream = stream
        self.session_id = session_id
        self._speaker_queue = speaker_queue
        self._request_inbound_audio = request_inbound_audio
        self._connect_timeout_seconds = max(0.2, float(connect_timeout_seconds))
        self._pc: RTCPeerConnection | None = None
        self._frame_iter: AsyncIterator[bytes] | None = None
        self._inbound_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._inbound_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=48)
        self._inbound_track_attached = False
        self.has_inbound_audio = False
        self._connected_event = asyncio.Event()
        self._failed_event = asyncio.Event()
        self._closed = False

    @property
    def is_healthy(self) -> bool:
        return (
            not self._closed and not self._failed_event.is_set() and self._connected_event.is_set()
        )

    def _enqueue_inbound_chunk(self, chunk: bytes | None) -> None:
        if chunk is None:
            with contextlib.suppress(asyncio.QueueEmpty):
                while True:
                    self._inbound_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._inbound_queue.put_nowait(None)
            return
        try:
            self._inbound_queue.put_nowait(chunk)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self._inbound_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._inbound_queue.put_nowait(chunk)

    def _schedule_failure_cleanup(self) -> None:
        self._failed_event.set()
        self._enqueue_inbound_chunk(None)
        if not self._closed and self._cleanup_task is None:
            with contextlib.suppress(RuntimeError):
                self._cleanup_task = asyncio.create_task(self.aclose())

    async def _consume_inbound_track(self, track: MediaStreamTrack) -> None:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=CAPTURE_SAMPLE_RATE)
        buf = bytearray()
        try:
            while not self._closed:
                raw_frame = await track.recv()
                if not isinstance(raw_frame, av.AudioFrame):
                    continue
                for resampled in resampler.resample(raw_frame):
                    plane_bytes = bytes(resampled.planes[0])[: resampled.samples * 2]
                    buf.extend(plane_bytes)
                    while len(buf) >= CAPTURE_CHUNK_BYTES_16K:
                        chunk = bytes(buf[:CAPTURE_CHUNK_BYTES_16K])
                        del buf[:CAPTURE_CHUNK_BYTES_16K]
                        self._enqueue_inbound_chunk(chunk)
        except asyncio.CancelledError:
            raise
        except MediaStreamError:
            pass
        except Exception as exc:
            if not self._closed:
                LOGGER.debug(
                    "go2rtc WebRTC inbound track ended on %s (%s): %s",
                    self.stream,
                    self.session_id,
                    exc,
                )
        finally:
            self._enqueue_inbound_chunk(None)

    async def start(self, client: httpx.AsyncClient) -> None:
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self._pc = pc

        # Keep sendonly speaker at mid:0 (MediaDescriptions[0]) so go2rtc v1.9.14 attaches ICE
        # candidates to an always-active m-line, and add recvonly at mid:1 so IsConsumer==True.
        if self._speaker_queue is not None:
            self._frame_iter = self._speaker_queue.iter_pcm24k_frames(pace_output=False)
            pc.addTransceiver(SpeakerMediaTrack(self._frame_iter), direction="sendonly")
        if self._request_inbound_audio or self._speaker_queue is not None:
            pc.addTransceiver("audio", direction="recvonly")

        @pc.on("track")
        def _on_track(track: MediaStreamTrack) -> None:
            if track.kind != "audio" or self._inbound_task is not None:
                return
            self._inbound_track_attached = True
            self._inbound_task = asyncio.create_task(self._consume_inbound_track(track))

        @pc.on("connectionstatechange")
        def _on_conn_state() -> None:
            state = pc.connectionState
            if state == "connected":
                self._connected_event.set()
            elif state in {"failed", "closed"}:
                self._schedule_failure_cleanup()

        @pc.on("iceconnectionstatechange")
        def _on_ice_state() -> None:
            if pc.iceConnectionState in {"failed", "closed"}:
                self._schedule_failure_cleanup()

        try:
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            if pc.iceGatheringState != "complete":
                gathered = asyncio.Event()

                @pc.on("icegatheringstatechange")
                def _on_gather() -> None:
                    if pc.iceGatheringState == "complete":
                        gathered.set()

                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(gathered.wait(), timeout=0.4)

            local = pc.localDescription
            if local is None:
                raise WebRtcTransportError("Missing local WebRTC SDP offer")

            resp = await client.post(
                f"{self.go2rtc_base_url}/api/webrtc",
                params={"src": self.stream},
                json={"type": local.type, "sdp": local.sdp},
                timeout=max(2.0, self._connect_timeout_seconds),
            )
            if resp.status_code >= 400:
                raise WebRtcTransportError(
                    f"go2rtc /api/webrtc rejected stream {self.stream!r} ({resp.status_code}): "
                    f"{resp.text.strip()[:200]}"
                )
            payload = resp.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("sdp"), str):
                raise WebRtcTransportError(
                    f"go2rtc /api/webrtc returned invalid answer payload on {self.stream!r}"
                )
            answer_sdp = payload["sdp"]
            answer_type = str(payload.get("type") or "answer")

            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer_sdp, type=answer_type))
            if pc.connectionState == "connected":
                self._connected_event.set()

            transceivers = pc.getTransceivers()
            recv_m_index = 1 if self._speaker_queue is not None else 0
            self.has_inbound_audio = (
                self._inbound_track_attached
                and _sdp_m_section_is_active_sender(answer_sdp, m_index=recv_m_index)
            )

            if self._speaker_queue is not None and (
                not transceivers or transceivers[0].currentDirection not in {"sendonly", "sendrecv"}
            ):
                raise WebRtcTransportError(
                    f"go2rtc rejected speaker backchannel track on {self.stream!r}"
                )
            if (
                self._speaker_queue is None
                and self._request_inbound_audio
                and (
                    not self.has_inbound_audio
                    or not transceivers
                    or transceivers[0].currentDirection not in {"recvonly", "sendrecv"}
                )
            ):
                raise WebRtcTransportError(
                    f"go2rtc offered no active inbound audio track on {self.stream!r}"
                )

            wait_connected = asyncio.create_task(self._connected_event.wait())
            wait_failed = asyncio.create_task(self._failed_event.wait())
            try:
                await asyncio.wait(
                    {wait_connected, wait_failed},
                    timeout=self._connect_timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for waiter in (wait_connected, wait_failed):
                    if not waiter.done():
                        waiter.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await waiter
            if not self._connected_event.is_set() or self._failed_event.is_set():
                raise WebRtcTransportError(
                    f"go2rtc WebRTC ICE/DTLS connection did not establish on {self.stream!r}"
                )
        except BaseException:
            await self.aclose()
            raise

    async def iter_inbound_pcm16_16k(self) -> AsyncIterator[bytes]:
        while not self._closed:
            chunk = await self._inbound_queue.get()
            if chunk is None:
                break
            yield chunk

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._inbound_task is not None and not self._inbound_task.done():
            self._inbound_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._inbound_task
        self._inbound_task = None
        if self._pc is not None:
            pc = self._pc
            self._pc = None
            with contextlib.suppress(Exception):
                await pc.close()
        if self._frame_iter is not None:
            frame_iter = self._frame_iter
            self._frame_iter = None
            aclose_fn = getattr(frame_iter, "aclose", None)
            if callable(aclose_fn):
                with contextlib.suppress(Exception):
                    await aclose_fn()
        self._enqueue_inbound_chunk(None)


async def iter_pyav_audio_pcm16_16k(
    source_url: str,
    *,
    chunk_bytes: int = CAPTURE_CHUNK_BYTES_16K,
) -> AsyncIterator[bytes]:
    """Decode audio in-process via PyAV into exact 16 kHz mono PCM16 chunks (zero ffmpeg binary)."""
    aligned = max(2, int(chunk_bytes) - (int(chunk_bytes) % 2))
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue(maxsize=32)
    stop_event = threading.Event()

    def _push(item: bytes | BaseException | None) -> None:
        if stop_event.is_set() and item is not None:
            return

        def _put() -> None:
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    _ = queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(item)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_put)

    def _worker() -> None:
        lower = source_url.strip().lower()
        options: dict[str, str] = {}
        is_network = "://" in lower
        if lower.startswith(("rtsp://", "rtsps://")):
            options = {
                "rtsp_transport": "tcp",
                "fflags": "nobuffer",
                "flags": "low_delay",
                "probesize": "32768",
                "analyzeduration": "0",
                "timeout": "1500000",
            }
        elif is_network:
            options = {
                "fflags": "nobuffer",
                "flags": "low_delay",
                "probesize": "32768",
                "analyzeduration": "0",
            }

        container = None
        try:
            container = (
                av.open(source_url, mode="r", options=options, timeout=(1.5, 1.0))
                if is_network
                else av.open(source_url, mode="r")
            )
            resampler = av.AudioResampler(format="s16", layout="mono", rate=CAPTURE_SAMPLE_RATE)
            buf = bytearray()
            for frame in container.decode(audio=0):
                if stop_event.is_set():
                    break
                for resampled in resampler.resample(frame):
                    plane = bytes(resampled.planes[0])[: resampled.samples * 2]
                    buf.extend(plane)
                    while len(buf) >= aligned:
                        if stop_event.is_set():
                            break
                        chunk = bytes(buf[:aligned])
                        del buf[:aligned]
                        _push(chunk)
            if not stop_event.is_set():
                even_rem = len(buf) - (len(buf) % 2)
                if even_rem >= MIN_CAPTURE_FRAME_BYTES_16K:
                    _push(bytes(buf[:even_rem]))
        except Exception as exc:
            if not stop_event.is_set():
                _push(exc)
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
            _push(None)

    thread = threading.Thread(target=_worker, name="pyav-mic-reader", daemon=True)
    thread.start()
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop_event.set()
