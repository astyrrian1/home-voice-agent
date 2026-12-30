#!/usr/bin/env python3
"""20-prompt visitor conversation benchmark against Halo HRX Loom (or deterministic dry-run)."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.settings import Settings

FROZEN_VISITOR_PROMPTS: tuple[tuple[str, str], ...] = (
    ("fedex_drop", "Hi, this is Alex with FedEx leaving a package on the porch."),
    ("ups_sig", "Hello, UPS here, I need a signature for a parcel."),
    ("usps_mail", "Postal service dropping an oversized box by the front door."),
    ("amazon_groceries", "Amazon Fresh delivery, your groceries are at the doorstep."),
    ("neighbor_parcel", "Hi, I am your neighbor Sam bringing over a misdelivered letter."),
    ("friend_visit", "Hey there, it is Taylor stopping by to say hello."),
    ("hvac_service", "Good afternoon, Austin HVAC here for the scheduled filter check."),
    ("plumber_appt", "Hi, this is Jordan from Lone Star Plumbing for the 2 PM appointment."),
    (
        "pest_control",
        "Quarterly exterior pest inspection—just letting you know before I check the yard.",
    ),
    ("fiber_tech", "AT&T fiber technician checking the line easement out front."),
    ("food_delivery", "DoorDash delivery, I set your lunch on the bench."),
    ("flowers", "Local florist delivering a bouquet for the household."),
    (
        "solar_solicitor",
        "Hi, we are offering free rooftop solar estimates in the neighborhood today.",
    ),
    ("roofing_solicitor", "Hey there, doing storm damage roof inspections on North Elm."),
    ("lost_pet", "Excuse me, have you seen a small tan terrier running down the street?"),
    ("wrong_address", "Sorry, is this 1404 North Elm or 1400?"),
    ("meter_reader", "City utility crew reading the water meter near the curb."),
    ("lawn_crew", "Landscaping crew finished mowing, heading out now."),
    ("urgent_water", "Hey, it looks like a sprinkler head near your sidewalk is geysering water."),
    ("goodbye_thanks", "Awesome, thank you so much, have a great afternoon!"),
)


def _dry_run_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            sse = (
                b'data: {"choices":[{"delta":{"content":"Thanks for letting me know, I will pass that along right now."}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 4800)
        return httpx.Response(200, json={"text": "ok"})

    return httpx.MockTransport(handler)


async def run_benchmark(
    *, dry_run: bool, repetitions: int, output_dir: Path | None
) -> dict[str, object]:
    cfg = Settings()
    lock = load_loom_lock(cfg.loom_lock_path)
    transport = _dry_run_transport() if dry_run else None
    engine = LoomConversationEngine(settings=cfg, lock=lock, http_transport=transport)

    ttfts_ms: list[float] = []
    first_audio_ms: list[float] = []
    records: list[dict[str, object]] = []

    for rep in range(repetitions):
        for prompt_id, visitor_text in FROZEN_VISITOR_PROMPTS:
            ctx = LoomSessionContext(session_id=f"bench-r{rep}-{prompt_id}")
            t0 = time.perf_counter()
            pcm_bytes = 0

            def _on_audio(chunk: bytes, _gen: int) -> None:
                nonlocal pcm_bytes
                pcm_bytes += len(chunk)

            res = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=_on_audio,
                override_visitor_text=visitor_text,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            ttft_val = res.llm_ttft_seconds * 1000.0
            fa_val = res.first_audio_seconds * 1000.0
            ttfts_ms.append(ttft_val)
            first_audio_ms.append(fa_val)
            records.append(
                {
                    "rep": rep,
                    "prompt_id": prompt_id,
                    "ttft_ms": round(ttft_val, 2),
                    "first_audio_ms": round(fa_val, 2),
                    "wall_ms": round(wall_ms, 2),
                    "pcm_bytes": pcm_bytes,
                    "reply": res.assistant_reply,
                }
            )

    sorted_fa = sorted(first_audio_ms)
    p95_idx = min(len(sorted_fa) - 1, round(0.95 * (len(sorted_fa) - 1)))
    summary = {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "dry_run": dry_run,
        "prompt_count": len(FROZEN_VISITOR_PROMPTS),
        "repetitions": repetitions,
        "total_turns": len(records),
        "median_ttft_ms": round(statistics.median(ttfts_ms), 2),
        "median_first_audio_ms": round(statistics.median(first_audio_ms), 2),
        "p95_first_audio_ms": round(sorted_fa[p95_idx], 2),
        "records": records,
    }
    if output_dir is not None:
        await asyncio.to_thread(_write_summary_json, output_dir, summary)
    await engine.aclose()
    return summary


def _write_summary_json(output_dir: Path, summary: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run", action="store_true", help="Run against deterministic in-memory Loom mock"
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out_dir = (
        args.output
        if args.output is not None
        else (None if args.dry_run else Path("reports/voice-bench/latest"))
    )
    summary = asyncio.run(
        run_benchmark(
            dry_run=args.dry_run,
            repetitions=max(1, args.repetitions),
            output_dir=out_dir,
        )
    )
    print(
        f"Completed {summary['total_turns']} turns | "
        f"median TTFT={summary['median_ttft_ms']}ms | "
        f"median first-audio={summary['median_first_audio_ms']}ms | "
        f"p95 first-audio={summary['p95_first_audio_ms']}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
