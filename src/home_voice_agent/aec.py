from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import shlex
from dataclasses import dataclass
from typing import Any


class AecUnavailableError(RuntimeError):
    """Raised when the 10 ms WebRTC APM AEC worker is missing, misconfigured, or unresponsive."""


@dataclass(frozen=True)
class AecCaptureFrame:
    pcm16_16k: bytes
    engine: str
    reference_ready: bool
    capture_peak: int
    capture_rms: int
    output_peak: int
    output_rms: int
    residual_echo_ratio: float
    erle_db: float
    residual_echo_likelihood: float
    voice_detected: bool
    suppressed: bool
    delay_ms: int = 0
    divergent_filter_fraction: float = 0.0


class WebRtcApmClient:
    """Async client for the JSONL stdin/stdout doorbell-webrtc-apm-worker process."""

    def __init__(
        self,
        *,
        command: str,
        stream_delay_ms: int = 160,
        require_native_engine: bool = True,
        request_timeout_seconds: float = 1.0,
    ) -> None:
        self.command = command.format(stream_delay_ms=int(stream_delay_ms))
        self.stream_delay_ms = int(stream_delay_ms)
        self.require_native_engine = bool(require_native_engine)
        self.request_timeout_seconds = max(0.1, float(request_timeout_seconds))
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._req_id = 0
        self.engine = ""
        self.internal_frame_ms = 0
        self.aec_enabled = False
        self.noise_suppression_enabled = False
        self.high_pass_filter_enabled = False
        self.capabilities: dict[str, Any] = {}

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    async def start(self) -> dict[str, Any]:
        args = shlex.split(self.command)
        if not args:
            raise AecUnavailableError("AEC worker command is empty")
        try:
            self._process = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise AecUnavailableError(f"Failed to start AEC worker {args[0]!r}: {exc}") from exc

        try:
            hello = await self._request({"type": "hello"})
            if not hello.get("ok"):
                raise AecUnavailableError(f"AEC hello failed: {hello.get('error')}")
            result = hello.get("result") or {}
            if not isinstance(result, dict):
                raise AecUnavailableError("AEC hello result must be an object")
            self.engine = str(result.get("engine") or "")
            self.internal_frame_ms = int(result.get("internal_frame_ms") or 0)
            self.aec_enabled = bool(result.get("aec_enabled"))
            self.noise_suppression_enabled = bool(result.get("noise_suppression_enabled"))
            self.high_pass_filter_enabled = bool(result.get("high_pass_filter_enabled"))
            caps = result.get("capabilities")
            self.capabilities = dict(caps) if isinstance(caps, dict) else {}

            if self.internal_frame_ms != 10:
                raise AecUnavailableError(
                    f"AEC worker must operate on 10ms frames, got {self.internal_frame_ms}ms"
                )
            if not self.aec_enabled:
                raise AecUnavailableError("AEC worker reported aec_enabled=false")
            if self.require_native_engine and self.engine != "native_webrtc_apm":
                raise AecUnavailableError(
                    f"Production requires 'native_webrtc_apm' engine, got {self.engine!r}"
                )
            return result
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        proc = self._process
        self._process = None
        if proc is None:
            return
        if proc.returncode is None and proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.write(b'{"id":0,"type":"shutdown"}\n')
                await proc.stdin.drain()
                proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=0.5)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=0.5)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
                await proc.stdin.wait_closed()
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            with contextlib.suppress(Exception):
                transport.close()
            for _ in range(5):
                if getattr(transport, "_closed", True):
                    break
                await asyncio.sleep(0)

    async def observe_render(self, pcm: bytes, *, sample_rate: int = 24000) -> dict[str, Any]:
        if not pcm:
            return {}
        resp = await self._request(
            {
                "type": "render",
                "sample_rate": int(sample_rate),
                "audio_b64": base64.b64encode(pcm).decode("ascii"),
            }
        )
        if not resp.get("ok"):
            raise AecUnavailableError(f"AEC render failed: {resp.get('error')}")
        res = resp.get("result")
        return dict(res) if isinstance(res, dict) else {}

    async def process_capture(self, pcm: bytes, *, sample_rate: int = 16000) -> AecCaptureFrame:
        resp = await self._request(
            {
                "type": "capture",
                "sample_rate": int(sample_rate),
                "audio_b64": base64.b64encode(pcm).decode("ascii"),
            }
        )
        if not resp.get("ok"):
            raise AecUnavailableError(f"AEC capture failed: {resp.get('error')}")
        res = resp.get("result") or {}
        out_pcm = base64.b64decode(res.get("output_audio_b64") or "")
        return AecCaptureFrame(
            pcm16_16k=out_pcm,
            engine=str(res.get("engine") or self.engine),
            reference_ready=bool(res.get("reference_ready")),
            capture_peak=int(res.get("capture_peak") or 0),
            capture_rms=int(res.get("capture_rms") or 0),
            output_peak=int(res.get("output_peak") or 0),
            output_rms=int(res.get("output_rms") or 0),
            residual_echo_ratio=float(res.get("residual_echo_ratio") or 0.0),
            erle_db=float(res.get("echo_return_loss_enhancement_db") or 0.0),
            residual_echo_likelihood=float(res.get("residual_echo_likelihood") or 0.0),
            voice_detected=bool(res.get("voice_detected")),
            suppressed=bool(res.get("suppressed")),
            delay_ms=(
                self.stream_delay_ms if res.get("delay_ms") is None else int(res["delay_ms"])
            ),
            divergent_filter_fraction=float(res.get("divergent_filter_fraction") or 0.0),
        )

    async def reset(self, *, stream_delay_ms: int | None = None) -> None:
        payload: dict[str, Any] = {"type": "reset"}
        clamped: int | None = None
        if stream_delay_ms is not None:
            clamped = max(0, min(500, int(stream_delay_ms)))
            payload["stream_delay_ms"] = clamped
        resp = await self._request(payload)
        if not resp.get("ok"):
            raise AecUnavailableError(f"AEC reset failed: {resp.get('error')}")
        if clamped is not None:
            self.stream_delay_ms = clamped

    async def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._process
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise AecUnavailableError("AEC worker is not running")
        if proc.returncode is not None:
            raise AecUnavailableError(f"AEC worker exited with code {proc.returncode}")
        stdin = proc.stdin
        stdout = proc.stdout

        async def _roundtrip() -> dict[str, Any]:
            async with self._lock:
                self._req_id += 1
                req_id = self._req_id
                msg = dict(payload)
                msg["id"] = req_id
                try:
                    stdin.write(json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\n")
                    await stdin.drain()
                    while True:
                        raw_line = await asyncio.wait_for(
                            stdout.readline(),
                            timeout=self.request_timeout_seconds,
                        )
                        if not raw_line:
                            raise AecUnavailableError("AEC worker closed stdout unexpectedly")
                        decoded = json.loads(raw_line.decode("utf-8"))
                        if not isinstance(decoded, dict):
                            raise AecUnavailableError("AEC worker emitted non-object JSON")
                        resp_id = decoded.get("id")
                        if isinstance(resp_id, int) and resp_id < req_id:
                            continue
                        if resp_id != req_id:
                            raise AecUnavailableError(
                                f"AEC worker response ID mismatch: expected {req_id}, got {resp_id}"
                            )
                        return decoded
                except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                    raise AecUnavailableError(f"AEC worker pipe failed: {exc}") from exc

        return await asyncio.shield(_roundtrip())


class WarmAecWorkerPool:
    """Reuses a single persistent warm WebRTC APM worker across /readyz probes and sessions."""

    def __init__(
        self,
        *,
        command: str,
        stream_delay_ms: int = 160,
        require_native_engine: bool = True,
    ) -> None:
        self.command = command
        self.stream_delay_ms = int(stream_delay_ms)
        self.require_native_engine = bool(require_native_engine)
        self._worker: WebRtcApmClient | None = None
        self._lock = asyncio.Lock()
        self._leased = False

    def _new_client(self, *, stream_delay_ms: int | None = None) -> WebRtcApmClient:
        delay = (
            self.stream_delay_ms
            if stream_delay_ms is None
            else max(0, min(500, int(stream_delay_ms)))
        )
        return WebRtcApmClient(
            command=self.command,
            stream_delay_ms=delay,
            require_native_engine=self.require_native_engine,
        )

    async def _ensure_warm_locked(self, *, stream_delay_ms: int | None = None) -> WebRtcApmClient:
        target_delay = (
            self.stream_delay_ms
            if stream_delay_ms is None
            else max(0, min(500, int(stream_delay_ms)))
        )
        if self._worker is not None and self._worker.is_running:
            try:
                await self._worker.reset(stream_delay_ms=target_delay)
                return self._worker
            except AecUnavailableError:
                await self._worker.stop()
                self._worker = None
        worker = self._new_client(stream_delay_ms=target_delay)
        await worker.start()
        self._worker = worker
        return worker

    async def acquire(self, *, stream_delay_ms: int | None = None) -> WebRtcApmClient:
        async with self._lock:
            if not self._leased:
                worker = await self._ensure_warm_locked(stream_delay_ms=stream_delay_ms)
                self._leased = True
                return worker
        # Fallback if a second caller overlaps during session teardown
        worker = self._new_client(stream_delay_ms=stream_delay_ms)
        await worker.start()
        return worker

    async def release(self, worker: WebRtcApmClient) -> None:
        async with self._lock:
            if worker is self._worker:
                self._leased = False
                if worker.is_running:
                    try:
                        await worker.reset()
                        return
                    except AecUnavailableError:
                        pass
                await worker.stop()
                self._worker = None
                return
        await worker.stop()

    async def probe(self) -> dict[str, Any]:
        async with self._lock:
            if self._leased and self._worker is not None and self._worker.is_running:
                return {
                    "ok": True,
                    "engine": self._worker.engine,
                    "internal_frame_ms": self._worker.internal_frame_ms,
                    "stream_delay_ms": self._worker.stream_delay_ms,
                    "capabilities": self._worker.capabilities,
                    "reused_warm_worker": True,
                }
            worker = await self._ensure_warm_locked()
            render_probe = (2500).to_bytes(2, "little", signed=True) * 240
            capture_probe = (1000).to_bytes(2, "little", signed=True) * 160
            await worker.observe_render(render_probe, sample_rate=24000)
            frame = await worker.process_capture(capture_probe, sample_rate=16000)
            if not frame.pcm16_16k:
                raise AecUnavailableError("AEC probe returned empty capture buffer")
            await worker.reset()
            return {
                "ok": True,
                "engine": worker.engine,
                "internal_frame_ms": worker.internal_frame_ms,
                "stream_delay_ms": worker.stream_delay_ms,
                "capabilities": worker.capabilities,
                "reused_warm_worker": True,
            }

    async def close(self) -> None:
        async with self._lock:
            worker = self._worker
            self._worker = None
            self._leased = False
        if worker is not None:
            await worker.stop()


async def probe_aec_worker(
    settings: object,
    *,
    pool: WarmAecWorkerPool | None = None,
) -> dict[str, Any]:
    """Passive in-memory AEC smoke check (reuses WarmAecWorkerPool when provided)."""
    if pool is not None:
        return await pool.probe()
    client = WebRtcApmClient(
        command=str(getattr(settings, "aec_worker_command", "")),
        stream_delay_ms=int(getattr(settings, "aec_stream_delay_ms", 160)),
        require_native_engine=bool(getattr(settings, "aec_require_native_engine", True)),
    )
    try:
        caps = await client.start()
        render_probe = (2500).to_bytes(2, "little", signed=True) * 240
        capture_probe = (1000).to_bytes(2, "little", signed=True) * 160
        await client.observe_render(render_probe, sample_rate=24000)
        frame = await client.process_capture(capture_probe, sample_rate=16000)
        if not frame.pcm16_16k:
            raise AecUnavailableError("AEC probe returned empty capture buffer")
        return {
            "ok": True,
            "engine": client.engine,
            "internal_frame_ms": client.internal_frame_ms,
            "stream_delay_ms": client.stream_delay_ms,
            "capabilities": caps.get("capabilities", {}),
        }
    finally:
        await client.stop()
