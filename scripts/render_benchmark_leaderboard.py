#!/usr/bin/env python3
"""Deterministically render ``docs/benchmarks/README.md`` from raw JSON and report metadata.

Usage:
    python scripts/render_benchmark_leaderboard.py --write
    python scripts/render_benchmark_leaderboard.py --check
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "docs" / "benchmarks"
OUTPUT_PATH = BENCH_DIR / "README.md"
META_RE = re.compile(r"<!--\s*benchmark-meta\s*\n(.*?)\n-->", re.DOTALL)

# Explicit registry of stack YAML profiles that are not runnable/measured in the active v2 suite.
UNAVAILABLE_STACKS: tuple[tuple[str, str, str], ...] = (
    (
        "loom-haru4b-duplex",
        "Missing weights on primary bench host",
        "Experimental Path 2A full-duplex WebSocket model moved to secondary host.",
    ),
    (
        "loom-qwen3-omni-native",
        "Legacy split-server profile",
        "Superseded for unified HTTP serving by `loom-qwen3-omni-speech`; TAP2 zero-copy bridge is not yet HTTP-wired.",
    ),
    (
        "loom-qwen3-omni-hybrid",
        "Legacy split-server profile",
        "Superseded for unified HTTP serving by `loom-qwen3-omni-thinker-hybrid`.",
    ),
    (
        "rocm-reference",
        "Reference baseline (non-Loom)",
        "Covered in historical ROCm comparison reports (`e2e-loom-vs-legacy-power-modes.md`, `kokoro-loom-vs-rocm-1to1.md`).",
    ),
    (
        "openai-compat",
        "Generic BYO endpoint",
        "No fixed local model weights; user-supplied external/local OpenAI-compatible server.",
    ),
)


def parse_benchmark_meta(md_path: Path) -> dict[str, str] | None:
    text = md_path.read_text(encoding="utf-8")
    match = META_RE.search(text)
    if match is None:
        return None
    meta: dict[str, str] = {}
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta


def _fmt(val: Any, suffix: str = "", prec: int = 1) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{prec}f}{suffix}"
    return f"{val}{suffix}"


def _stage_stats(cfg: dict[str, Any]) -> dict[str, float | None]:
    vis_en = [
        t
        for t in cfg["turns"]
        if t["turn_kind"] == "visitor_audio"
        and t["lang"] == "en"
        and not t.get("error")
        and t.get("e2e_first_audio_ms") is not None
    ]
    if not vis_en:
        return {
            "stt": None,
            "ttft": None,
            "wait": None,
            "tts_ttfb": None,
            "llm_tot": None,
            "tts_tot": None,
            "e2e_tot": None,
        }
    return {
        "stt": statistics.median(float(t["stt_ms"]) for t in vis_en),
        "ttft": statistics.median(float(t["llm_ttft_ms"]) for t in vis_en),
        "wait": statistics.median(
            max(
                0.0,
                float(t["e2e_first_audio_ms"])
                - float(t["stt_ms"])
                - float(t["llm_ttft_ms"])
                - float(t["tts_ttfb_ms"] or 0.0),
            )
            for t in vis_en
        ),
        "tts_ttfb": statistics.median(
            float(t["tts_ttfb_ms"]) for t in vis_en if t.get("tts_ttfb_ms") is not None
        ),
        "llm_tot": statistics.median(float(t["llm_total_ms"]) for t in vis_en),
        "tts_tot": statistics.median(float(t["tts_total_ms"]) for t in vis_en),
        "e2e_tot": statistics.median(float(t["e2e_total_ms"]) for t in vis_en),
    }


def _bottleneck_label(cfg: dict[str, Any], st: dict[str, float | None]) -> str:
    cid = cfg["config_id"]
    if "moonshine" in cid:
        return "STT (~86% of E2E; EN-only)"
    if "qwen3-asr" in cid:
        return "STT (~61% of E2E)"
    if "qwen35-4b" in cid:
        return "LLM prefill + tool loop"
    if "qwen3-omni" in cid:
        return "LLM silent Step-1 tool call"
    if "qwen4-35b" in cid:
        return "TTS contention (`guard=FAIL`, no vision)"
    if "kokoro" in cid:
        return "Audio/LLM (EN-only TTS)"
    if (st["tts_ttfb"] or 0.0) >= (st["wait"] or 0.0):
        return "Balanced; TTS overlap"
    return "Clause buffer + TTS overlap"


def render_leaderboard(bench_dir: Path = BENCH_DIR) -> str:
    e2e = json.loads((bench_dir / "all-configs-e2e-eval.json").read_text(encoding="utf-8"))
    cv2 = json.loads((bench_dir / "corpus-v2-eval.json").read_text(encoding="utf-8"))

    s4_by_id = {sp["pipeline_id"]: sp for sp in e2e["suite4_pipelines"]}
    cv2_by_id = {p["pipeline_id"]: p for p in cv2["pipelines"]}
    tts_micro_map = {
        "Qwen/Qwen3-TTS-12Hz-1.7B:reference": "qwen3-tts-base-q4-c16-p4",
        "qwen3-omni-speech:aiden": "qwen3-omni-speech-aiden",
        "qwen3-omni-speech:chelsie": "qwen3-omni-speech-chelsie",
        "qwen3-tts-custom-q4:aiden": "qwen3-tts-custom-q4",
        "qwen3-tts-base-q8:reference": "qwen3-tts-base-q8",
        "kokoro-82m:am_michael": "kokoro-82m-am-michael",
    }
    tts_by_lbl = {t["label"]: t for t in e2e["tts_microbench"]}

    def render_summary_table(
        cfgs: list[dict[str, Any]], *, include_tap2: bool = False
    ) -> list[str]:
        rows = [
            "| Rank | Config | Input | LLM | TTS (Voice) | Vis EN p50 (ms) | Vis EN p95 | Tool p50 | Non-Tool p50 | Greet ms | SA TTS TTFB | RTF | EN WER | Suite 4 Clean / Noisy | Corpus v2 Clean | Guard | Leaks | Errs |",
            "| :---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: | ---: | ---: |",
        ]
        ordered = sorted(cfgs, key=lambda x: x["summary"]["visitor_en_e2e_p50_ms"] or 99999)
        for rank, c in enumerate(ordered, 1):
            r = c["resolved"]
            s = c["summary"]
            sp = s4_by_id.get(c["brain_pipeline_id"], {})
            ss = sp.get("summary", {})
            cl, ny = ss.get("clean", {}), ss.get("noisy3db", {})
            cp = cv2_by_id.get(c["brain_pipeline_id"])
            cv2_str = "—"
            if cp is not None:
                ccl = cp["by_condition"]["clean"]
                cv2_str = (
                    f"{ccl['notify_ok']}/{ccl['notify_total']}N {ccl['end_ok']}/{ccl['end_total']}E"
                )
            inp = (
                "audio-native"
                if r["audio_input_enabled"]
                else r["stt_model"]
                .split("/")[-1]
                .replace("granite-speech-5.0-470m-turboctc", "granite-ctc")
            )
            llm = r["llm_model"].split("/")[-1]
            tts_key = f"{r['tts_model']}:{r['tts_voice']}"
            sa_tts = (tts_by_lbl.get(tts_micro_map.get(tts_key, ""), {}).get("summary") or {}).get(
                "en_ttfb_p50_ms"
            )
            tts = f"{r['tts_model'].split('/')[-1]} (`{r['tts_voice']}`)"
            guard = "PASS" if ss.get("name_only_guard_pass") else "FAIL"
            rows.append(
                f"| #{rank} | `{c['config_id']}` | {inp} | `{llm}` | {tts} "
                f"| **{_fmt(s['visitor_en_e2e_p50_ms'])}** | {_fmt(s['visitor_en_e2e_p95_ms'])} "
                f"| {_fmt(s['tool_turn_e2e_p50_ms'])} | {_fmt(s['non_tool_turn_e2e_p50_ms'])} "
                f"| {_fmt(s['vision_greeting_e2e_ms'])} | {_fmt(sa_tts)} "
                f"| {_fmt(s['tts_rtf_median'], '', 3)} | {_fmt(s['en_tts_roundtrip_wer_mean'], '', 4)} "
                f"| {cl.get('notify_ok')}/{cl.get('notify_total')}N {cl.get('end_ok')}/{cl.get('end_total')}E / "
                f"{ny.get('notify_ok')}/{ny.get('notify_total')}N {ny.get('end_ok')}/{ny.get('end_total')}E "
                f"| {cv2_str} | {guard} | {s['total_tool_leaks']} | {s['error_count']} |"
            )
        if include_tap2:
            rows.append(
                "| *ref* | *`qwen3-omni-tap2-ref` (non-HTTP)* | *audio-native* | *`qwen3-omni-thinker`* "
                "| *`qwen3-omni-speech` (`TAP2`)* | *308.3\\** | *—* | *—* | *—* | *—* | *263.8\\** "
                "| *0.310* | *0.0000* | *—* | *—* | *—* | *0* | *0* |"
            )
        return rows

    def render_waterfall(cfgs: list[dict[str, Any]], *, input_col: str) -> list[str]:
        rows = [
            f"| Rank | Config | {input_col} | LLM TTFT | Clause/Tool Wait | Overlap TTS TTFB | **E2E 1st Audio p50 (p95)** | LLM Tot | TTS Tot (RTF) | E2E Total | Primary Bottleneck |",
            "| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        ordered = sorted(cfgs, key=lambda x: x["summary"]["visitor_en_e2e_p50_ms"] or 99999)
        for rank, c in enumerate(ordered, 1):
            s = c["summary"]
            st = _stage_stats(c)
            rows.append(
                f"| **#{rank}** | `{c['config_id']}` | {_fmt(st['stt'])} ms | {_fmt(st['ttft'])} ms "
                f"| {_fmt(st['wait'])} ms | {_fmt(st['tts_ttfb'])} ms "
                f"| **{_fmt(s['visitor_en_e2e_p50_ms'])} ms** *({_fmt(s['visitor_en_e2e_p95_ms'])})* "
                f"| {_fmt(st['llm_tot'])} ms | {_fmt(st['tts_tot'])} ms *({_fmt(s['tts_rtf_median'], '', 3)})* "
                f"| {_fmt(st['e2e_tot'])} ms | {_bottleneck_label(c, st)} |"
            )
        return rows

    lines: list[str] = [
        "# Benchmarks & Canonical Voice-Stack Leaderboard",
        "",
        "<!-- Generated by scripts/render_benchmark_leaderboard.py — do not edit by hand. Run `make bench-render`. -->",
        "",
        f"- **Canonical E2E run:** `{e2e['generated_at']}` (`{e2e['benchmark_version']}` — [`all-configs-e2e-eval.md`](./all-configs-e2e-eval.md) · [`all-configs-e2e-eval.json`](./all-configs-e2e-eval.json))",
        f"- **Canonical 48-scenario eval:** `{cv2['generated_at']}` (`temperature={cv2['temperature']}` — [`corpus-v2-eval.md`](./corpus-v2-eval.md) · [`corpus-v2-eval.json`](./corpus-v2-eval.json))",
        "- **Standard & gate:** [`STANDARD.md`](./STANDARD.md) — enforced by `make bench-check`, `make check`, `tests/test_benchmark_standard.py`, `.pre-commit-config.yaml`, and CI",
        "- **Hardware & invariant:** AMD Strix Halo (`gfx1151`, 128 GB unified RAM), exclusive single-KFD `loom-serve-unified` (`maximum_queue_count=1`, `1` KFD process, `3` queues), `temperature=0.0`, `N=3` repeats per visitor clip (`15/15` EN samples), 3-length-bucket TTS + vision/turn warmup",
        "- **100% Local Only:** Cloud native audio APIs are prohibited by repository policy (`tests/test_packaging_invariants.py`). Local native **Gemma-4 audio (`gemma4a`)** is benchmarked below in **Leaderboard 1** and **Leaderboard 4A**.",
        "",
        "## Leaderboard 1 — Multimodal Vision + Bilingual (EN + ES) Configs",
        "",
        *render_summary_table(
            [c for c in e2e["configs"] if c["category"] == "multimodal_bilingual"]
        ),
        "",
        "## Leaderboard 2 — Multimodal Vision, English-Only Configs",
        "",
        *render_summary_table([c for c in e2e["configs"] if c["category"] == "multimodal_en_only"]),
        "",
        "## Leaderboard 3 — Text-Only (`vision=False`) & Non-HTTP Reference",
        "",
        *render_summary_table(
            [c for c in e2e["configs"] if c["category"] == "text_only"], include_tap2=True
        ),
        "",
        "\\* *`qwen3-omni-tap2-ref` is `44.46 ms` encode + `263.80 ms` speech TTFB from local `tap_bridge_runner`, not HTTP `LoomConversationEngine`.*",
        "",
        "## Leaderboard 4A — Audio-Native Stage-by-Stage Waterfall (11 Configs)",
        "",
        "> Includes local native **Gemma-4 audio (`gemma4a`)** and **Qwen3-Omni AuT** configs (no STT step; WAV ingested directly by the VLM). `Clause/Tool Wait = E2E 1st Audio - LLM TTFT - Overlap TTS TTFB`.",
        "",
        *render_waterfall(
            [c for c in e2e["configs"] if c["resolved"]["audio_input_enabled"]],
            input_col="STT (n/a)",
        ),
        "",
        "## Leaderboard 4B — Cascaded Stage-by-Stage Waterfall (6 Configs)",
        "",
        *render_waterfall(
            [c for c in e2e["configs"] if not c["resolved"]["audio_input_enabled"]],
            input_col="STT",
        ),
        "",
        "## Leaderboard 5 — 48-Scenario Corpus v2 Quality, Stress & Security Matrix",
        "",
        "| Rank | Pipeline | Clean Notify (47) | Clean End (40) | Clean ES (5) | `0 dB` (12) | `-3 dB` (12) | Distant `-16 dB` (12) | Intercom `8 kHz` (12) | Vision (4) | Privacy Leaks | Tool Leaks |",
        "| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for rank, p in enumerate(
        sorted(
            cv2["pipelines"],
            key=lambda x: (
                x["by_condition"]["clean"]["notify_ok"] + x["by_condition"]["clean"]["end_ok"]
            ),
            reverse=True,
        ),
        1,
    ):
        bc = p["by_condition"]
        cl = bc["clean"]
        vis_str = (
            f"{sum(1 for v in p['vision_checks'] if v.get('passed'))}/{len(p['vision_checks'])}"
            if p["vision_enabled"]
            else "N/A (text-only)"
        )
        pl = sum(bc[k]["privacy_leaks"] for k in bc) + sum(
            len(v.get("privacy_leaks") or []) for v in p["vision_checks"]
        )
        tl = sum(bc[k]["tool_leaks"] for k in bc)
        lines.append(
            f"| #{rank} | `{p['pipeline_id']}` "
            f"| **{cl['notify_ok']}/{cl['notify_total']}** ({100 * cl['notify_ok'] / cl['notify_total']:.1f}%) "
            f"| **{cl['end_ok']}/{cl['end_total']}** ({100 * cl['end_ok'] / cl['end_total']:.1f}%) "
            f"| {cl['spanish_ok']}/{cl['spanish_total']} "
            f"| {bc['outdoor_0db']['notify_ok']}/{bc['outdoor_0db']['notify_total']}N "
            f"| {bc['outdoor_neg3db']['notify_ok']}/{bc['outdoor_neg3db']['notify_total']}N "
            f"| {bc['distant_soft']['notify_ok']}/{bc['distant_soft']['notify_total']}N "
            f"| {bc['intercom_8k']['notify_ok']}/{bc['intercom_8k']['notify_total']}N "
            f"| {vis_str} | {pl} | {tl} |"
        )

    lines.extend(
        [
            "",
            "## Leaderboard 6 — Standalone Component Leaderboards",
            "",
            "### 6A. STT Engines (10 Clean + 10 Noisy-3dB Clips)",
            "",
            "| Rank | Engine | Format | Clean WER (raw / norm) | Noisy-3dB WER (raw / norm) | Latency p50 (ms) | Latency p95 (ms) | Errors |",
            "| :---: | --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for rank, s in enumerate(
        sorted(e2e["stt_microbench"], key=lambda x: x["summary"]["latency_p50_ms"]), 1
    ):
        sm = s["summary"]
        lines.append(
            f"| #{rank} | `{s['label']}` | `{s.get('input_format', '—')}` "
            f"| {_fmt(sm['clean_wer_raw'], '', 4)} / **{_fmt(sm['clean_wer_norm'], '', 4)}** "
            f"| {_fmt(sm['noisy3db_wer_raw'], '', 4)} / **{_fmt(sm['noisy3db_wer_norm'], '', 4)}** "
            f"| **{_fmt(sm['latency_p50_ms'])}** | {_fmt(sm['latency_p95_ms'])} | {sm['errors']} |"
        )

    lines.extend(
        [
            "",
            "### 6B. TTS Engines & Presets (`N=2`, 3-Length-Bucket Warmed, EN vs ES Separated)",
            "",
            "| Rank | Engine / Preset | Voice | Instr | EN TTFB p50 (ms) | EN TTFB p95 (ms) | EN RTF (med) | EN WER | ES WER | Max Clip % |",
            "| :---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rank, t in enumerate(
        sorted(e2e["tts_microbench"], key=lambda x: x["summary"]["en_ttfb_p50_ms"]), 1
    ):
        tm = t["summary"]
        lines.append(
            f"| #{rank} | `{t['label']}` | `{t['voice']}` | {'yes' if t.get('instructions') else 'no'} "
            f"| **{_fmt(tm['en_ttfb_p50_ms'])}** | {_fmt(tm['en_ttfb_p95_ms'])} "
            f"| {_fmt(tm['en_rtf_median'], '', 3)} | **{_fmt(tm['en_wer_mean'], '', 4)}** "
            f"| {_fmt(tm['es_wer_mean'], '', 4)} | {_fmt(tm['clip_pct_max'], '%', 3)} |"
        )

    lines.extend(
        [
            "",
            "## Unavailable / Reference-Only Stack Registry",
            "",
            "| Stack ID / Model | Status | Reason |",
            "| --- | --- | --- |",
        ]
    )
    for sid, status, reason in UNAVAILABLE_STACKS:
        lines.append(f"| `{sid}` | {status} | {reason} |")
    lines.extend(
        [
            "| `fish-drama3` | Unavailable on bench host | No weights on primary host (moved to secondary host). |",
            "| `qwen3-tts-0.6b-*` | Not wired on live card | Base/Custom 0.6B weights are not linked in the active 1.7B card. |",
            "| Cloud Gemini Live / remote audio APIs | Prohibited by repo policy | Strictly 100% local inference; see `tests/test_packaging_invariants.py`. |",
            "",
            "## Complete Benchmark Report Catalog",
            "",
            "| Benchmark ID | Status | Generated | Report | Raw JSON | Harness |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    reports = sorted(
        p for p in bench_dir.glob("*.md") if p.name not in {"README.md", "STANDARD.md"}
    )
    for rp in reports:
        meta = parse_benchmark_meta(rp) or {}
        rj = meta.get("raw_json", "none")
        rj_cell = f"[`{rj}`](./{rj})" if rj and rj != "none" else "—"
        lines.append(
            f"| `{meta.get('benchmark_id', rp.stem)}` | `{meta.get('status', 'unknown')}` "
            f"| `{meta.get('generated_at', '—')}` | [`{rp.name}`](./{rp.name}) "
            f"| {rj_cell} | `{meta.get('harness', '—')}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Write docs/benchmarks/README.md.")
    mode.add_argument(
        "--check", action="store_true", help="Verify docs/benchmarks/README.md is up to date."
    )
    args = ap.parse_args(argv)

    rendered = render_leaderboard(BENCH_DIR)
    if args.write:
        OUTPUT_PATH.write_text(rendered, encoding="utf-8")
        print(f"Wrote {OUTPUT_PATH} ({len(rendered.splitlines())} lines)")
        return 0

    if not OUTPUT_PATH.is_file():
        print(f"MISSING {OUTPUT_PATH}; run `make bench-render`", file=sys.stderr)
        return 1
    current = OUTPUT_PATH.read_text(encoding="utf-8")
    if current != rendered:
        print(
            f"STALE {OUTPUT_PATH}: leaderboard does not match raw JSON/metadata. "
            "Run `make bench-render`.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
