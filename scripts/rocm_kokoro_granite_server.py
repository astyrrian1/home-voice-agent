#!/usr/bin/env python3
"""Tuned PyTorch ROCm speech sidecar for 1:1 Kokoro + Granite benchmarking.

Serves:
- POST /v1/audio/transcriptions  (ibm-granite/granite-speech-5.0-470m-turboctc, BF16 ROCm)
- POST /v1/audio/speech          (hexgrad/Kokoro-82M, BF16 ROCm + FP32 iSTFT guard, MIOPEN_FIND_MODE=FAST)
- GET  /v1/models

Returns X-Compute-Ms header on /v1/audio/speech so callers can inspect both
loopback HTTP end-to-end latency and pure synchronized GPU compute time.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response
from pydantic import BaseModel


def _add_extra_site_packages(extra_site: str) -> None:
    if extra_site and Path(extra_site).is_dir() and extra_site not in sys.path:
        sys.path.append(extra_site)


class SpeechRequest(BaseModel):
    model: str = "hexgrad/Kokoro-82M"
    input: str
    voice: str = "bm_george"
    speed: float = 1.0
    response_format: str = "pcm"


def _resolve_granite_snapshot(cache_root: Path) -> Path:
    snaps = sorted((cache_root / "snapshots").glob("*"))
    if not snaps:
        raise FileNotFoundError(f"No Granite snapshot found under {cache_root}")
    return snaps[-1]


def _extract_pcm16_16k(raw_bytes: bytes, content_type: str) -> bytes:
    if raw_bytes[:4] == b"RIFF" or "wav" in content_type.lower():
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            return wf.readframes(wf.getnframes())
    return raw_bytes


def build_app(
    *,
    kokoro_ckpt_dir: Path,
    granite_cache_dir: Path | None,
    enable_stt: bool,
    extra_site: str,
) -> FastAPI:
    _add_extra_site_packages(extra_site)
    from kokoro import KModel
    from misaki import espeak

    kokoro_model = (
        KModel(
            config=str(kokoro_ckpt_dir / "config.json"),
            model=str(kokoro_ckpt_dir / "kokoro-v1_0.pth"),
            repo_id="hexgrad/Kokoro-82M",
        )
        .to("cuda")
        .eval()
    )
    # Guard stft.inverse in FP32 to avoid PyTorch ROCm BComplex32 NotImplementedError
    orig_inv = kokoro_model.decoder.generator.stft.inverse

    def _fp32_inverse(magnitude: Any, phase: Any) -> Any:
        with torch.amp.autocast("cuda", enabled=False):
            return orig_inv(magnitude.float(), phase.float())

    kokoro_model.decoder.generator.stft.inverse = _fp32_inverse

    voices_dir = kokoro_ckpt_dir / "voices"
    voice_packs: dict[str, Any] = {}
    for vname in ("bm_george", "am_onyx", "af_heart"):
        vpath = voices_dir / f"{vname}.pt"
        if vpath.is_file():
            voice_packs[vname] = torch.load(str(vpath), weights_only=True).to("cuda")

    g2p_by_lang = {
        "en-gb": espeak.EspeakG2P(language="en-gb"),
        "en-us": espeak.EspeakG2P(language="en-us"),
    }

    def _synth_kokoro(text: str, voice: str, speed: float) -> tuple[bytes, float]:
        pack = voice_packs.get(voice)
        if pack is None:
            pack = voice_packs["bm_george"]
        lang = "en-gb" if voice.startswith(("bm_", "bf_")) else "en-us"
        ps = g2p_by_lang[lang](text)[0][:510]
        if not ps:
            return b"", 0.0
        ref_s = pack[len(ps) - 1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = kokoro_model(ps, ref_s, speed=float(speed), return_output=True)
        torch.cuda.synchronize()
        compute_ms = (time.perf_counter() - t0) * 1000.0
        audio_np = out.audio.float().cpu().numpy()
        pcm16 = (np.clip(audio_np, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        return pcm16, compute_ms

    # Warmup representative shapes so MIOPEN_FIND_MODE=FAST caches kernels before timing
    for warm_txt in (
        "No problem, have a good night.",
        "I have let the household know you are at the front door.",
        "Welcome to fourteen hundred North Elm. Please tell me your name and how I can help you.",
    ):
        _synth_kokoro(warm_txt, "bm_george", 1.0)

    stt_recognizer: Any = None
    if enable_stt and granite_cache_dir is not None:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from granite_ctc_rocm_bench import GraniteSpeech5CtcRecognizer

        snap_dir = _resolve_granite_snapshot(granite_cache_dir)
        stt_recognizer = GraniteSpeech5CtcRecognizer(
            checkpoint_dir=snap_dir,
            device="cuda",
            enable_compile=False,
        )
        # Warmup Granite STT with 1.5s of low-level noise
        warm_pcm = (np.zeros(24000, dtype="<i2")).tobytes()
        stt_recognizer.transcribe_pcm16_16k(warm_pcm)

    app = FastAPI(title="ROCm Kokoro + Granite Benchmark Server")

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        models: list[dict[str, Any]] = [
            {"id": "hexgrad/Kokoro-82M", "object": "model", "owned_by": "rocm-bench"}
        ]
        if stt_recognizer is not None:
            models.append(
                {
                    "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                    "object": "model",
                    "owned_by": "rocm-bench",
                }
            )
        return {"object": "list", "data": models}

    @app.post("/v1/audio/speech")
    def synthesize(req: SpeechRequest) -> Response:
        pcm, compute_ms = _synth_kokoro(req.input, req.voice, req.speed)
        return Response(
            content=pcm,
            media_type="audio/pcm",
            headers={"X-Compute-Ms": f"{compute_ms:.3f}"},
        )

    @app.post("/v1/audio/transcriptions")
    async def transcribe(request: Request) -> dict[str, str]:
        if stt_recognizer is None:
            return {"text": ""}
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return {"text": ""}
        raw = await upload.read()
        ctype = str(getattr(upload, "content_type", "") or "")
        pcm16 = _extract_pcm16_16k(raw, ctype)
        text = stt_recognizer.transcribe_pcm16_16k(pcm16)
        return {"text": text}

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=13330)
    parser.add_argument(
        "--kokoro-ckpt",
        default=str(Path.home() / "halo-loom/src/kokoro-tts-loom/checkpoint"),
    )
    parser.add_argument(
        "--granite-cache",
        default=str(
            Path.home()
            / ".cache/huggingface/hub/models--ibm-granite--granite-speech-5.0-470m-turboctc"
        ),
    )
    parser.add_argument(
        "--extra-site",
        default=str(
            Path.home() / "halo-loom/src/kokoro-tts-loom/.venv-build/lib/python3.13/site-packages"
        ),
    )
    parser.add_argument("--no-stt", action="store_true")
    args = parser.parse_args()

    app = build_app(
        kokoro_ckpt_dir=Path(args.kokoro_ckpt),
        granite_cache_dir=None if args.no_stt else Path(args.granite_cache),
        enable_stt=not args.no_stt,
        extra_site=args.extra_site,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
