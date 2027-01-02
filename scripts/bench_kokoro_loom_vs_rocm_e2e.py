#!/usr/bin/env python3
"""Controlled, block-alternated 1:1 benchmark: HRX Loom vs. PyTorch/llama.cpp ROCm with Kokoro-82M.

Eliminates all major confounders:
1. Strict 1:1 model parity on every slot:
   - STT: ibm-granite/granite-speech-5.0-470m-turboctc (same checkpoint)
   - VLM/LLM: google/gemma-4-E4B-it Q4_K_M + mmproj-F16 + Q8_0 speculative drafter (draft_depth=3)
   - TTS: hexgrad/Kokoro-82M (same checkpoint, bm_george @ 1.0x strict parity, HTTP loopback PCM)
2. Strict GPU mutual exclusion: only ONE stack (Loom or ROCm) runs on gfx1151 per block.
3. Block alternation across rounds (N=5 isolated TTS, N=3 E2E 6-turn) to cancel thermal/clock drift.
4. Identical prompt (prompts/concierge_system.md with empty LOCAL_PROMPTS_DIR), temperature=0.0,
   identical 1024x576 JPEG, identical 6 pre-synthesized 16 kHz visitor WAV clips.
5. Full provenance & fairness telemetry: DPM power level, GPU temp/power, reply char counts,
   tool-call fidelity, and waveform parity checks.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import http.client
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Canonical 8 doorbell phrases matching docs/benchmarks/tts-and-turn-by-turn-qwen3-vs-kokoro.md
CANONICAL_8_PHRASES: tuple[tuple[str, str], ...] = (
    ("u1_short_ack", "No problem, have a good night."),
    ("u2_identity", "I am the house manager, how can I help you this evening?"),
    ("u3_intake_ask", "Sorry, I did not catch that. What brings you by?"),
    ("u4_notify_ack", "Thanks, I have let the household know you are here with a package."),
    (
        "u5_delivery_dir",
        "Please leave the parcel by the front door, and someone will grab it shortly.",
    ),
    (
        "u6_decline",
        "I am afraid I can only notify the household if you have a specific reason for stopping by.",
    ),
    (
        "u7_greeting",
        "Welcome to fourteen hundred North Elm. Please tell me your name and how I can help you.",
    ),
    (
        "u8_long_reply",
        "I understand, but I must ask if there is anything I can help you with regarding a delivery or a scheduled visit.",
    ),
)

E2E_TURNS: tuple[tuple[str, str], ...] = (
    ("T1_greeting_name", "Hi there, my name is Alex."),
    ("T2_identity_q", "Wait, who am I talking to?"),
    ("T3_delivery_notify", "I have a FedEx package that needs a signature."),
    ("T4_post_notify_chat", "It is pretty chilly out here this morning."),
    ("T5_follow_up", "Should I just leave it by the front bench if nobody comes out?"),
    ("T6_farewell", "Sounds good, thanks a lot, have a great morning."),
)

LOOM_UNITS = (
    "home-perimeter-agent.service",
    "home-voice-agent.service",
    "halo-loom-wyoming.service",
    "halo-kokoro-loom.service",
    "halo-frigate-vlm.service",
    "halo-loom-llm.service",
    "halo-loom-serve.service",
)


def _read_gpu_telemetry() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in sorted(Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level")):
        try:
            out["dpm_level"] = p.read_text().strip()
            break
        except OSError:
            pass
    for hw in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            name = (hw / "name").read_text().strip()
        except OSError:
            continue
        if name == "amdgpu":
            for fname, key, scale in (
                ("temp1_input", "gpu_edge_temp_c", 1000.0),
                ("power1_average", "gpu_power_avg_w", 1_000_000.0),
                ("power1_cap", "gpu_power_cap_w", 1_000_000.0),
            ):
                fp = hw / fname
                if fp.is_file():
                    with contextlib.suppress(OSError, ValueError):
                        out[key] = round(int(fp.read_text().strip()) / scale, 2)
            break
    return out


def _systemctl_user(action: str, *units: str) -> None:
    subprocess.run(["systemctl", "--user", action, *units], check=False)


def _wait_http_models(port: int, needle: str, timeout_s: float = 90.0) -> str:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as resp:
                if resp.status == 200:
                    raw: str = resp.read().decode("utf-8", errors="replace")
                    if not needle or needle.lower() in raw.lower():
                        return raw
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(
        f"Timed out waiting for http://127.0.0.1:{port}/v1/models containing {needle!r}"
    )


def _terminate_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _http_synth_pcm(
    port: int, model_id: str, text: str, voice: str, speed: float
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model_id,
            "input": text,
            "voice": voice,
            "speed": speed,
            "response_format": "pcm",
        }
    ).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    t0 = time.perf_counter()
    conn.request(
        "POST", "/v1/audio/speech", body=payload, headers={"Content-Type": "application/json"}
    )
    resp = conn.getresponse()
    if resp.status != 200:
        body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"TTS HTTP {resp.status} on :{port}: {body[:200]}")
    compute_hdr = resp.getheader("X-Compute-Ms")
    chunks: list[bytes] = []
    ttfb_ms: float | None = None
    while True:
        chunk = resp.read(4096)
        if not chunk:
            break
        if ttfb_ms is None:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
        chunks.append(chunk)
    total_ms = (time.perf_counter() - t0) * 1000.0
    conn.close()
    pcm = b"".join(chunks)
    audio_s = len(pcm) / (24000 * 2)
    return {
        "ttfb_ms": ttfb_ms if ttfb_ms is not None else total_ms,
        "total_ms": total_ms,
        "compute_ms": float(compute_hdr) if compute_hdr is not None else None,
        "audio_s": audio_s,
        "pcm": pcm,
    }


def _pcm_stats(pcm: bytes) -> dict[str, float]:
    n = len(pcm) // 2
    if n == 0:
        return {"duration_s": 0.0, "rms": 0.0}
    samples = struct.unpack(f"<{n}h", pcm[: n * 2])
    rms = math.sqrt(sum(s * s for s in samples) / n) / 32768.0
    return {"duration_s": round(n / 24000.0, 3), "rms": round(rms, 5)}


def _pcm_cosine_and_mad(p1: bytes, p2: bytes) -> tuple[bool, float, int]:
    exact = p1 == p2
    n = min(len(p1), len(p2)) // 2
    if n == 0:
        return exact, 0.0, 0
    s1 = struct.unpack(f"<{n}h", p1[: n * 2])
    s2 = struct.unpack(f"<{n}h", p2[: n * 2])
    dot = sum(a * b for a, b in zip(s1, s2, strict=True))
    n1 = math.sqrt(sum(a * a for a in s1)) or 1.0
    n2 = math.sqrt(sum(b * b for b in s2)) or 1.0
    mad = max(abs(a - b) for a, b in zip(s1, s2, strict=True))
    return exact, dot / (n1 * n2), mad


# ---------------------------------------------------------------------------
# E2E container worker (runs inside localhost/home-voice-agent:0.1.0)
# ---------------------------------------------------------------------------
async def _run_e2e_worker(
    *,
    backend: str,
    llm_url: str,
    stt_url: str,
    tts_url: str,
    tts_model: str,
    tts_voice: str,
    tts_speed: float,
    jpeg_bytes: bytes,
    warmup_jpeg_bytes: bytes,
    visitor_clips: dict[str, bytes],
    empty_local: Path,
) -> dict[str, Any]:
    from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
    from home_voice_agent.loom_lock import load_loom_lock
    from home_voice_agent.rocm_engine import RocmConversationEngine
    from home_voice_agent.rocm_lock import load_rocm_lock
    from home_voice_agent.settings import Settings

    os.environ["LOCAL_PROMPTS_DIR"] = str(empty_local)

    if backend == "loom":
        cfg = Settings(
            passive_mode=False,
            inference_backend="loom",
            loom_lock_path=Path("/app/locks/loom-models.json"),
            local_prompts_dir=empty_local,
            loom_speech_url=stt_url,
            loom_llm_url=llm_url,
            loom_tts_url=tts_url,
            loom_tts_model=tts_model,
            loom_tts_voice=tts_voice,
            loom_tts_speed=tts_speed,
            loom_llm_temperature=0.0,
        )
        engine: Any = LoomConversationEngine(settings=cfg, lock=load_loom_lock(cfg.loom_lock_path))
    else:
        cfg = Settings(
            passive_mode=False,
            inference_backend="rocm",
            rocm_lock_path=Path("/app/locks/rocm-models.json"),
            local_prompts_dir=empty_local,
            rocm_llm_url=llm_url,
            rocm_speech_url=stt_url,
            loom_tts_voice=tts_voice,
            loom_tts_speed=tts_speed,
            loom_llm_temperature=0.0,
        )
        lock = load_rocm_lock(cfg.rocm_lock_path)
        engine = RocmConversationEngine(settings=cfg, lock=lock)
        engine.tts_model_id = tts_model

    # Warmup 1 throwaway short turn so LLM KV allocator / HTTP pool / ROCm caches are warm
    warm_ctx = LoomSessionContext(
        session_id=f"bench-warm-{backend}-{time.time_ns()}",
        occupants_home_count=2,
        door_state="closed",
        trigger_reason="physical_button_edge",
        environment_context="Local time: Tuesday, Dec 29, 9:30 AM (morning, sun above horizon). Outdoor weather: clear, 45°F.",
    )
    await engine.prefill_session_context(ctx=warm_ctx, snapshot_jpeg=warmup_jpeg_bytes)
    await engine.run_visitor_turn(
        ctx=warm_ctx,
        pcm16_16k=visitor_clips["T1_greeting_name"],
        generation_id=1,
        is_cancelled=lambda: False,
        on_tts_pcm24k=lambda _c, _g: None,
    )

    # Timed deterministic 6-turn session
    ctx = LoomSessionContext(
        session_id=f"bench-timed-{backend}-{time.time_ns()}",
        occupants_home_count=2,
        door_state="closed",
        trigger_reason="physical_button_edge",
        environment_context="Local time: Tuesday, Dec 29, 9:30 AM (morning, sun above horizon). Outdoor weather: clear, 45°F.",
    )
    t_pre = time.perf_counter()
    await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=jpeg_bytes)
    prefill_ms = (time.perf_counter() - t_pre) * 1000.0

    turns_out: list[dict[str, Any]] = []
    for idx, (tid, expected_text) in enumerate(E2E_TURNS, start=1):
        pcm_chunks: list[bytes] = []
        t0 = time.perf_counter()

        def _collect_pcm(chunk: bytes, _g: int, buf: list[bytes] = pcm_chunks) -> None:
            buf.append(chunk)

        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=visitor_clips[tid],
            generation_id=idx + 1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=_collect_pcm,
        )
        total_turn_ms = (time.perf_counter() - t0) * 1000.0
        pcm_all = b"".join(pcm_chunks)
        audio_s = len(pcm_all) / (24000 * 2)
        turns_out.append(
            {
                "turn": idx,
                "id": tid,
                "expected_visitor": expected_text,
                "stt_transcript": res.visitor_transcript,
                "stt_ms": round(res.stt_latency_seconds * 1000.0, 2),
                "ttft_ms": round(res.llm_ttft_seconds * 1000.0, 2),
                "first_audio_ms": round(res.first_audio_seconds * 1000.0, 2),
                "total_turn_ms": round(total_turn_ms, 2),
                "audio_s": round(audio_s, 3),
                "reply_chars": len(res.assistant_reply),
                "reply": res.assistant_reply,
                "notified": res.notification is not None,
                "end_session": bool(res.end_session_requested),
            }
        )

    await engine.aclose()
    return {
        "backend": backend,
        "prefill_ms": round(prefill_ms, 2),
        "visual_summary": ctx.visual_summary,
        "turns": turns_out,
    }


def _generate_deterministic_assets(work_dir: Path, loom_kokoro_port: int) -> tuple[Path, Path]:
    """Generate deterministic 1024x576 JPEG and 6 visitor 16 kHz PCM clips once for both stacks."""
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(clips_dir, 0o777)
    jpeg_path = work_dir / "porch_1024x576.jpg"

    gen_script = work_dir / "gen_assets.py"
    gen_script.write_text(
        f"""
import io, json, urllib.request
from pathlib import Path
import av, numpy as np

arr = np.zeros((576, 1024, 3), dtype=np.uint8)
arr[:, :, 0] = np.linspace(40, 140, 1024, dtype=np.uint8)[None, :]
arr[:, :, 1] = np.linspace(55, 160, 576, dtype=np.uint8)[:, None]
arr[:, :, 2] = 90
frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
buf = io.BytesIO()
with av.open(buf, mode="w", format="image2pipe") as c:
    st = c.add_stream("mjpeg", rate=1)
    st.width, st.height, st.pix_fmt = 1024, 576, "yuvj420p"
    for pkt in st.encode(frame):
        c.mux(pkt)
    for pkt in st.encode():
        c.mux(pkt)
Path("/work/porch_1024x576.jpg").write_bytes(buf.getvalue())

w_arr = np.zeros((576, 1024, 3), dtype=np.uint8)
w_arr[:, :, 0] = 175
w_arr[:, :, 1] = np.linspace(180, 35, 1024, dtype=np.uint8)[None, :]
w_arr[:, :, 2] = np.linspace(25, 210, 576, dtype=np.uint8)[:, None]
w_frame = av.VideoFrame.from_ndarray(w_arr, format="rgb24")
w_buf = io.BytesIO()
with av.open(w_buf, mode="w", format="image2pipe") as c:
    st = c.add_stream("mjpeg", rate=1)
    st.width, st.height, st.pix_fmt = 1024, 576, "yuvj420p"
    for pkt in st.encode(w_frame):
        c.mux(pkt)
    for pkt in st.encode():
        c.mux(pkt)
Path("/work/warmup_1024x576.jpg").write_bytes(w_buf.getvalue())

turns = {json.dumps(list(E2E_TURNS))}
for tid, text in turns:
    req = urllib.request.Request(
        "http://127.0.0.1:{loom_kokoro_port}/v1/audio/speech",
        data=json.dumps({{"model": "hexgrad/Kokoro-82M", "input": text, "voice": "af_heart", "response_format": "pcm"}}).encode(),
        headers={{"Content-Type": "application/json"}},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pcm24 = np.frombuffer(r.read(), dtype="<i2").astype(np.float32)
    n16 = int(round(len(pcm24) * 16000 / 24000))
    idx = np.linspace(0, len(pcm24) - 1, n16)
    pcm16 = np.interp(idx, np.arange(len(pcm24)), pcm24).clip(-32767, 32767).astype("<i2")
    Path(f"/work/clips/{{tid}}.pcm").write_bytes(pcm16.tobytes())
print("ASSETS_OK", len(buf.getvalue()))
"""
    )
    subprocess.run(
        [
            "podman",
            "run",
            "--rm",
            "--network=host",
            "--entrypoint",
            "python3",
            "-v",
            f"{work_dir}:/work:Z",
            "localhost/home-voice-agent:0.1.0",
            "/work/gen_assets.py",
        ],
        check=True,
    )
    return clips_dir, jpeg_path


def _start_loom_kokoro(kokoro_root: Path, variant: str, port: int) -> subprocess.Popen[Any]:
    loom_serve = str(Path.home() / "halo-loom/.venv/bin/loom-serve")
    model_arg = (
        "--model=model.json"
        if variant == "generator_conv"
        else f"--model=build/{variant}/model.json"
    )
    proc = subprocess.Popen(
        [
            loom_serve,
            model_arg,
            "--preset=custom",
            "--device=amdgpu://0?completion_spin_ns=2000000",
            "--pool_backing=fixed",
            "--workers=8",
            f"--listen=127.0.0.1:{port}",
        ],
        cwd=str(kokoro_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_http_models(port, "Kokoro", timeout_s=60.0)
    return proc


def _start_rocm_speech(
    server_script: Path, port: int, *, enable_stt: bool
) -> subprocess.Popen[Any]:
    cmd = [sys.executable, str(server_script), "--host", "127.0.0.1", "--port", str(port)]
    if not enable_stt:
        cmd.append("--no-stt")
    env = dict(os.environ)
    env["MIOPEN_FIND_MODE"] = "FAST"
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_http_models(port, "Kokoro", timeout_s=120.0)
    return proc


def _start_rocm_llama_server(port: int) -> subprocess.Popen[Any]:
    param_dir = Path.home() / "halo-loom/models/gemma-4-E4B-it/parameter"
    cmd = [
        "/usr/bin/llama-server",
        "-m",
        str(param_dir / "gemma-4-E4B-it-Q4_K_M.gguf"),
        "--mmproj",
        str(param_dir / "mmproj-F16.gguf"),
        "--spec-draft-model",
        str(param_dir / "gemma-4-E4B-it-assistant.Q8_0.gguf"),
        "--spec-draft-n-max",
        "3",
        "-ngl",
        "999",
        "--spec-draft-ngl",
        "999",
        "-fa",
        "on",
        "--jinja",
        "-np",
        "2",
        "-c",
        "16384",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_http_models(port, "", timeout_s=90.0)
    return proc


def run_host_benchmark(args: argparse.Namespace) -> None:
    kokoro_root = Path(args.kokoro_root)
    server_script = Path(__file__).resolve().parent / "rocm_kokoro_granite_server.py"
    this_script = Path(__file__).resolve()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    work_dir = Path(tempfile.mkdtemp(prefix="kokoro_1to1_bench_"))
    os.chmod(work_dir, 0o777)

    # Stop all Loom units before starting so GPU is 100% idle and mutually exclusive
    print("[bench] Stopping all Loom systemd units for strict GPU mutual exclusion...", flush=True)
    _systemctl_user("stop", *LOOM_UNITS)
    time.sleep(2.0)

    telemetry_start = _read_gpu_telemetry()
    iso_configs = [
        ("bm_george_1.0x", "bm_george", 1.0),
        ("bm_george_1.2x", "bm_george", 1.2),
        ("am_onyx_1.05x", "am_onyx", 1.05),
    ]
    iso_engines = ("loom_generator_conv", "loom_prefetch", "rocm_bf16")
    iso_raw: dict[str, dict[str, list[dict[str, Any]]]] = {
        e: {c[0]: [] for c in iso_configs} for e in iso_engines
    }
    iso_ref_pcm: dict[str, dict[tuple[str, str], bytes]] = {e: {} for e in iso_engines}

    e2e_engines = ("loom_genconv_1_0x", "loom_prefetch_1_0x", "rocm_kokoro_bf16_1_0x")
    e2e_rounds: dict[str, list[dict[str, Any]]] = {e: [] for e in e2e_engines}

    try:
        # 0. Generate deterministic JPEG + 6 visitor clips once using Loom prefetch
        print(
            "[bench] Generating deterministic 1024x576 JPEG and 6 visitor 16 kHz clips...",
            flush=True,
        )
        p_gen = _start_loom_kokoro(kokoro_root, "generator_conv", 13393)
        try:
            _generate_deterministic_assets(work_dir, 13393)
        finally:
            _terminate_proc(p_gen)
            time.sleep(1.0)

        # 1. Experiment A — Isolated TTS (N=5 alternating blocks x 8 canonical phrases)
        print(
            f"[bench] Experiment A: Isolated TTS ({args.tts_blocks} alternating blocks x 8 phrases)...",
            flush=True,
        )
        for blk in range(args.tts_blocks):
            order = iso_engines if blk % 2 == 0 else tuple(reversed(iso_engines))
            for eng in order:
                if eng == "loom_generator_conv":
                    port = 13393
                    proc = _start_loom_kokoro(kokoro_root, "generator_conv", port)
                elif eng == "loom_prefetch":
                    port = 13393
                    proc = _start_loom_kokoro(kokoro_root, "prefetch", port)
                else:
                    port = 13394
                    proc = _start_rocm_speech(server_script, port, enable_stt=False)
                try:
                    # Warmup 2 calls before timed block
                    _http_synth_pcm(
                        port, "hexgrad/Kokoro-82M", CANONICAL_8_PHRASES[0][1], "bm_george", 1.0
                    )
                    _http_synth_pcm(
                        port, "hexgrad/Kokoro-82M", CANONICAL_8_PHRASES[6][1], "am_onyx", 1.05
                    )
                    for cfg_name, voice, speed in iso_configs:
                        for uid, phrase in CANONICAL_8_PHRASES:
                            res = _http_synth_pcm(port, "hexgrad/Kokoro-82M", phrase, voice, speed)
                            if blk == 0:
                                iso_ref_pcm[eng][(cfg_name, uid)] = res["pcm"]
                            iso_raw[eng][cfg_name].append(
                                {
                                    "block": blk + 1,
                                    "uid": uid,
                                    "ttfb_ms": round(res["ttfb_ms"], 3),
                                    "total_ms": round(res["total_ms"], 3),
                                    "compute_ms": round(res["compute_ms"], 3)
                                    if res["compute_ms"] is not None
                                    else None,
                                    "audio_s": round(res["audio_s"], 4),
                                }
                            )
                finally:
                    _terminate_proc(proc)
                    time.sleep(0.8)
            print(
                f"  [iso] block {blk + 1}/{args.tts_blocks} done | telem={_read_gpu_telemetry()}",
                flush=True,
            )

        # 2. Experiment B — Controlled 1:1 End-to-End 6-Turn Conversation (N=3 alternating blocks)
        print(
            f"[bench] Experiment B: 1:1 E2E 6-Turn ({args.e2e_rounds} alternating blocks, temp=0.0, 1.0x)...",
            flush=True,
        )
        for rd in range(args.e2e_rounds):
            order = e2e_engines if rd % 2 == 0 else tuple(reversed(e2e_engines))
            for eng in order:
                procs: list[subprocess.Popen[Any]] = []
                used_systemd_loom = False
                try:
                    if eng in ("loom_genconv_1_0x", "loom_prefetch_1_0x"):
                        variant = "generator_conv" if eng == "loom_genconv_1_0x" else "prefetch"
                        _systemctl_user("start", "halo-loom-serve.service", "halo-loom-llm.service")
                        used_systemd_loom = True
                        _wait_http_models(13320, "granite", timeout_s=90.0)
                        _wait_http_models(13321, "gemma", timeout_s=90.0)
                        procs.append(_start_loom_kokoro(kokoro_root, variant, 13393))
                        backend_flag = "loom"
                        llm_url = "http://127.0.0.1:13321"
                        stt_url = "http://127.0.0.1:13320"
                        tts_url = "http://127.0.0.1:13393"
                    else:
                        procs.append(_start_rocm_llama_server(13331))
                        procs.append(_start_rocm_speech(server_script, 13330, enable_stt=True))
                        backend_flag = "rocm"
                        llm_url = "http://127.0.0.1:13331"
                        stt_url = "http://127.0.0.1:13330"
                        tts_url = "http://127.0.0.1:13330"

                    telem_pre = _read_gpu_telemetry()
                    out_file = work_dir / f"e2e_{eng}_r{rd + 1}.json"
                    subprocess.run(
                        [
                            "podman",
                            "run",
                            "--rm",
                            "--network=host",
                            "--entrypoint",
                            "python3",
                            "-v",
                            f"{work_dir}:/work:Z",
                            "-v",
                            f"{this_script}:/bench_driver.py:ro,Z",
                            "localhost/home-voice-agent:0.1.0",
                            "/bench_driver.py",
                            "--e2e-worker",
                            "--worker-backend",
                            backend_flag,
                            "--worker-llm-url",
                            llm_url,
                            "--worker-stt-url",
                            stt_url,
                            "--worker-tts-url",
                            tts_url,
                            "--worker-tts-model",
                            "hexgrad/Kokoro-82M",
                            "--worker-tts-voice",
                            "bm_george",
                            "--worker-tts-speed",
                            "1.0",
                            "--worker-clips-dir",
                            "/work/clips",
                            "--worker-jpeg",
                            "/work/porch_1024x576.jpg",
                            "--worker-out",
                            f"/work/{out_file.name}",
                        ],
                        check=True,
                    )
                    rec = json.loads(out_file.read_text())
                    rec["round"] = rd + 1
                    rec["telemetry_pre"] = telem_pre
                    rec["telemetry_post"] = _read_gpu_telemetry()
                    e2e_rounds[eng].append(rec)
                    fa_med = statistics.median(t["first_audio_ms"] for t in rec["turns"])
                    print(
                        f"  [e2e r{rd + 1}] {eng:24s} | prefill={rec['prefill_ms']:6.1f}ms | med_fa={fa_med:6.1f}ms | T3_notify={rec['turns'][2]['notified']} T6_end={rec['turns'][5]['end_session']}",
                        flush=True,
                    )
                finally:
                    for p in reversed(procs):
                        _terminate_proc(p)
                    if used_systemd_loom:
                        _systemctl_user("stop", "halo-loom-llm.service", "halo-loom-serve.service")
                    time.sleep(1.5)
    finally:
        print("[bench] Restoring all production Loom systemd units...", flush=True)
        _systemctl_user(
            "start",
            "halo-loom-serve.service",
            "halo-loom-llm.service",
            "halo-frigate-vlm.service",
            "halo-kokoro-loom.service",
            "halo-loom-wyoming.service",
            "home-voice-agent.service",
        )

    # Summarize isolated TTS + parity
    iso_summary: dict[str, Any] = {}
    for cfg_name, _, _ in iso_configs:
        iso_summary[cfg_name] = {}
        for eng in iso_engines:
            rows = iso_raw[eng][cfg_name]
            ttfbs = [r["ttfb_ms"] for r in rows]
            tots = [r["total_ms"] for r in rows]
            comps = [r["compute_ms"] for r in rows if r["compute_ms"] is not None]
            tot_audio = sum(r["audio_s"] for r in rows)
            tot_wall_s = sum(tots) / 1000.0
            iso_summary[cfg_name][eng] = {
                "samples": len(rows),
                "ttfb_med_ms": round(statistics.median(ttfbs), 2),
                "ttfb_p95_ms": round(sorted(ttfbs)[int(0.95 * (len(ttfbs) - 1))], 2),
                "total_med_ms": round(statistics.median(tots), 2),
                "total_p95_ms": round(sorted(tots)[int(0.95 * (len(tots) - 1))], 2),
                "compute_med_ms": round(statistics.median(comps), 2) if comps else None,
                "throughput_x_rt": round(tot_audio / tot_wall_s, 2) if tot_wall_s > 0 else 0.0,
                "rtf_med": round(
                    statistics.median(
                        (r["total_ms"] / 1000.0) / r["audio_s"] for r in rows if r["audio_s"] > 0
                    ),
                    5,
                ),
            }

    exact_cnt = 0
    min_cos = 1.0
    max_mad = 0
    dur_diffs: list[float] = []
    for key, p_pref_bytes in iso_ref_pcm["loom_prefetch"].items():
        p_gen_bytes = iso_ref_pcm["loom_generator_conv"][key]
        ex, cos, mad = _pcm_cosine_and_mad(p_pref_bytes, p_gen_bytes)
        if ex:
            exact_cnt += 1
        min_cos = min(min_cos, cos)
        max_mad = max(max_mad, mad)
        st_pref = _pcm_stats(p_pref_bytes)
        st_rocm = _pcm_stats(iso_ref_pcm["rocm_bf16"][key])
        dur_diffs.append(abs(st_pref["duration_s"] - st_rocm["duration_s"]))

    parity = {
        "genconv_vs_prefetch_exact_bytes": f"{exact_cnt}/{len(iso_ref_pcm['loom_prefetch'])}",
        "genconv_vs_prefetch_min_cosine": round(min_cos, 6),
        "genconv_vs_prefetch_max_abs_diff": max_mad,
        "prefetch_vs_rocm_median_dur_diff_s": round(statistics.median(dur_diffs), 3),
    }

    # Summarize E2E
    e2e_summary: dict[str, Any] = {}
    for eng in e2e_engines:
        rds = e2e_rounds[eng]
        per_turn = []
        for idx, (tid, _) in enumerate(E2E_TURNS):
            ts = [r["turns"][idx] for r in rds]
            per_turn.append(
                {
                    "turn": idx + 1,
                    "id": tid,
                    "stt_med_ms": round(statistics.median(t["stt_ms"] for t in ts), 1),
                    "ttft_med_ms": round(statistics.median(t["ttft_ms"] for t in ts), 1),
                    "first_audio_med_ms": round(
                        statistics.median(t["first_audio_ms"] for t in ts), 1
                    ),
                    "first_audio_max_ms": round(max(t["first_audio_ms"] for t in ts), 1),
                    "total_turn_med_ms": round(
                        statistics.median(t["total_turn_ms"] for t in ts), 1
                    ),
                    "audio_med_s": round(statistics.median(t["audio_s"] for t in ts), 2),
                    "reply_chars_med": int(statistics.median(t["reply_chars"] for t in ts)),
                    "notified_count": sum(1 for t in ts if t["notified"]),
                    "end_count": sum(1 for t in ts if t["end_session"]),
                    "sample_stt": ts[0]["stt_transcript"],
                    "sample_reply": ts[0]["reply"],
                }
            )
        e2e_summary[eng] = {
            "prefill_med_ms": round(statistics.median(r["prefill_ms"] for r in rds), 1),
            "all6_first_audio_med_ms": round(
                statistics.median(t["first_audio_med_ms"] for t in per_turn), 1
            ),
            "all6_total_turn_med_ms": round(
                statistics.median(t["total_turn_med_ms"] for t in per_turn), 1
            ),
            "s1_first_audio_med_ms": round(
                statistics.median(
                    t["first_audio_med_ms"] for t in per_turn if t["turn"] in (1, 2, 4, 5)
                ),
                1,
            ),
            "s2_first_audio_med_ms": round(
                statistics.median(t["first_audio_med_ms"] for t in per_turn if t["turn"] in (3, 6)),
                1,
            ),
            "stt_med_ms": round(statistics.median(t["stt_med_ms"] for t in per_turn), 1),
            "ttft_s1_med_ms": round(
                statistics.median(t["ttft_med_ms"] for t in per_turn if t["turn"] in (1, 2, 4, 5)),
                1,
            ),
            "per_turn": per_turn,
            "rounds": rds,
        }

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "kernel": platform.release(),
        "telemetry_start": telemetry_start,
        "telemetry_end": _read_gpu_telemetry(),
        "controls": {
            "tts_blocks": args.tts_blocks,
            "tts_phrases": len(CANONICAL_8_PHRASES),
            "e2e_rounds": args.e2e_rounds,
            "e2e_turns": len(E2E_TURNS),
            "temperature": 0.0,
            "e2e_tts_speed": 1.0,
            "e2e_tts_voice": "bm_george",
            "local_prompts_dir": "empty (generic repo prompts/concierge_system.md only)",
            "gpu_mutual_exclusion": True,
            "block_alternated": True,
        },
        "isolated_tts_parity": parity,
        "isolated_tts_summary": iso_summary,
        "e2e_summary": e2e_summary,
        "isolated_tts_raw": iso_raw,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[bench] Wrote full machine-readable report to {out_path}", flush=True)
    print("\n=== ISOLATED TTS SUMMARY (N=5 alternating blocks x 8 canonical phrases) ===")
    for cfg_name in iso_summary:
        print(f"--- {cfg_name} ---")
        for eng, s in iso_summary[cfg_name].items():
            comp = (
                f" (gpu_compute={s['compute_med_ms']}ms)" if s["compute_med_ms"] is not None else ""
            )
            print(
                f"  {eng:15s}: ttfb={s['ttfb_med_ms']:6.2f}ms | total={s['total_med_ms']:6.2f}ms (p95={s['total_p95_ms']:6.2f}ms) | {s['throughput_x_rt']:5.1f}x RT{comp}"
            )
    print("PARITY:", parity)
    print("\n=== CONTROLLED 1:1 E2E 6-TURN SUMMARY (N=3 alternating blocks, temp=0.0, 1.0x) ===")
    for eng, s in e2e_summary.items():
        print(
            f"  {eng:24s}: prefill={s['prefill_med_ms']:6.1f}ms | stt={s['stt_med_ms']:4.1f}ms | ttft_s1={s['ttft_s1_med_ms']:4.1f}ms | fa_med={s['all6_first_audio_med_ms']:6.1f}ms (s1={s['s1_first_audio_med_ms']:5.1f}ms s2={s['s2_first_audio_med_ms']:6.1f}ms) | tot_med={s['all6_total_turn_med_ms']:6.1f}ms"
        )
        for t in s["per_turn"]:
            print(
                f"    T{t['turn']} {t['id']:19s} stt={t['stt_med_ms']:4.1f} ttft={t['ttft_med_ms']:5.1f} fa={t['first_audio_med_ms']:6.1f} tot={t['total_turn_med_ms']:6.1f} chars={t['reply_chars_med']:3d} notify={t['notified_count']}/3 end={t['end_count']}/3"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e2e-worker", action="store_true")
    parser.add_argument("--worker-backend", default="loom")
    parser.add_argument("--worker-llm-url", default="")
    parser.add_argument("--worker-stt-url", default="")
    parser.add_argument("--worker-tts-url", default="")
    parser.add_argument("--worker-tts-model", default="hexgrad/Kokoro-82M")
    parser.add_argument("--worker-tts-voice", default="bm_george")
    parser.add_argument("--worker-tts-speed", type=float, default=1.0)
    parser.add_argument("--worker-clips-dir", default="")
    parser.add_argument("--worker-jpeg", default="")
    parser.add_argument("--worker-out", default="")
    parser.add_argument("--tts-blocks", type=int, default=5)
    parser.add_argument("--e2e-rounds", type=int, default=3)
    parser.add_argument("--kokoro-root", default=str(Path.home() / "halo-loom/src/kokoro-tts-loom"))
    parser.add_argument("--output", default="/tmp/bench_kokoro_loom_vs_rocm_1to1.json")
    args = parser.parse_args()

    if args.e2e_worker:
        empty_local = Path("/tmp/bench_empty_local_prompts")
        empty_local.mkdir(parents=True, exist_ok=True)
        jpeg_bytes = Path(args.worker_jpeg).read_bytes()
        warmup_jpeg_path = Path(args.worker_jpeg).with_name("warmup_1024x576.jpg")
        warmup_jpeg_bytes = (
            warmup_jpeg_path.read_bytes() if warmup_jpeg_path.is_file() else jpeg_bytes
        )
        clips_dir = Path(args.worker_clips_dir)
        visitor_clips = {tid: (clips_dir / f"{tid}.pcm").read_bytes() for tid, _ in E2E_TURNS}
        result = asyncio.run(
            _run_e2e_worker(
                backend=args.worker_backend,
                llm_url=args.worker_llm_url,
                stt_url=args.worker_stt_url,
                tts_url=args.worker_tts_url,
                tts_model=args.worker_tts_model,
                tts_voice=args.worker_tts_voice,
                tts_speed=args.worker_tts_speed,
                jpeg_bytes=jpeg_bytes,
                warmup_jpeg_bytes=warmup_jpeg_bytes,
                visitor_clips=visitor_clips,
                empty_local=empty_local,
            )
        )
        Path(args.worker_out).write_text(json.dumps(result, indent=2))
        return

    run_host_benchmark(args)


if __name__ == "__main__":
    main()
