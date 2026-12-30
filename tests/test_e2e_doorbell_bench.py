from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import av
import httpx
import pytest

from home_voice_agent.loom_text import extract_inline_tool_calls
from run_e2e_doorbell_bench import (
    DOORBELL_SCENARIOS,
    FROZEN_VISITOR_UTTERANCES,
    BackendProfileConfig,
    LegacyBackendTransport,
    build_synthetic_porch_jpeg,
    cap_internal_clip_pauses_pcm16_16k,
    compute_distribution_stats,
    compute_word_error_rate,
    main,
    pcm16_to_wav_bytes,
    resample_pcm16_mono,
    run_e2e_suite,
    synthesize_harmonic_speech_pcm16_16k,
)


def test_porch_snapshot_jpeg_is_valid_1024x576_baseline_image() -> None:
    jpeg_bytes = build_synthetic_porch_jpeg(1024, 576)
    assert jpeg_bytes[:2] == b"\xff\xd8"
    assert jpeg_bytes[-2:] == b"\xff\xd9"
    assert len(jpeg_bytes) > 4000

    dec: Any = av.CodecContext.create("mjpeg", "r")
    frames = dec.decode(av.Packet(jpeg_bytes))
    assert len(frames) == 1
    assert frames[0].width == 1024
    assert frames[0].height == 576


def test_word_error_rate_and_distribution_stats_edge_cases() -> None:
    wer_exact, sim_exact = compute_word_error_rate(
        "This is Alex with FedEx, I need a signature for a parcel.",
        "this is alex with fedex i need a signature for a parcel",
    )
    assert wer_exact == 0.0
    assert sim_exact == 1.0

    wer_sub, sim_sub = compute_word_error_rate("hello world today", "hello world tomorrow")
    assert wer_sub == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert 0.5 < sim_sub < 1.0

    empty_stats = compute_distribution_stats([])
    assert empty_stats["count"] == 0.0
    assert empty_stats["median"] == 0.0

    stats = compute_distribution_stats([100.0, 200.0, 300.0, 400.0, 1000.0])
    assert stats["count"] == 5.0
    assert stats["median"] == 300.0
    assert stats["mean"] == 400.0
    assert stats["p95"] > 800.0


def test_resample_and_wav_wrapping_roundtrip() -> None:
    pcm16k = synthesize_harmonic_speech_pcm16_16k("Hi there, good afternoon.")
    assert len(pcm16k) > 32000
    assert len(pcm16k) % 2 == 0

    pcm24k = resample_pcm16_mono(pcm16k, src_rate=16000, dst_rate=24000, target_peak=12000)
    expected_24k_len = len(pcm16k) * 24000 // 16000
    assert abs(len(pcm24k) - expected_24k_len) <= 128

    wav_bytes = pcm16_to_wav_bytes(pcm16k, sample_rate=16000)
    assert wav_bytes[:4] == b"RIFF"
    assert len(wav_bytes) == len(pcm16k) + 44

    # Verify mid-sentence comma pause > 470ms is capped to <= 220ms while preserving voiced speech
    voiced_chunk = b"\x00\x10" * (320 * 10)  # 200 ms voiced
    long_pause = b"\x00\x00" * (320 * 35)  # 700 ms silence (> 470 ms END_SILENCE_MS)
    raw_with_pause = voiced_chunk + long_pause + voiced_chunk
    capped = cap_internal_clip_pauses_pcm16_16k(raw_with_pause, max_pause_ms=220)
    assert len(capped) == len(voiced_chunk) * 2 + (640 * 11)


def test_legacy_adapter_normalizes_null_assistant_tool_call_content() -> None:
    adapted = LegacyBackendTransport._adapt_chat_payload(
        {
            "model": "gemma-4-E4B-it",
            "messages": [
                {"role": "user", "content": "FedEx parcel here."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function"}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
            ],
            "max_completion_tokens": 140,
            "stream": True,
        }
    )
    assert adapted["cache_prompt"] is True
    assert adapted["max_tokens"] == 140
    assert adapted["messages"][1]["content"] == ""


def test_e2e_suite_dry_run_exercises_loom_and_legacy_multiturn_barge_in_and_cues(
    tmp_path: Path,
) -> None:
    clips_dir = tmp_path / "frozen-clips"
    report_path = tmp_path / "out" / "e2e_report.json"

    report = asyncio.run(
        run_e2e_suite(
            backends=("loom", "rocm", "legacy"),
            dry_run=True,
            warmup_repetitions=0,
            repetitions=1,
            power_mode_label="balanced",
            nominal_tdp_watts=85,
            clips_dir=clips_dir,
            output_path=report_path,
        )
    )

    assert report_path.is_file()
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["power_mode"] == "balanced"
    assert persisted["nominal_tdp_watts"] == 85
    assert persisted["porch_snapshot_resolution"] == "1024x576"
    assert persisted["end_silence_ms"] == 470
    assert len(persisted["scenarios"]) == len(DOORBELL_SCENARIOS)

    # Verify frozen visitor clips were persisted and reusable
    manifest = json.loads((clips_dir / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest.keys()) == set(FROZEN_VISITOR_UTTERANCES.keys())

    for backend_name in ("loom", "rocm", "legacy"):
        b_res = report["backends"][backend_name]
        assert b_res["timed_sessions"] == 4
        assert b_res["timed_turns_total"] == 8
        assert b_res["timed_visitor_audio_turns"] == 6
        assert b_res["timed_agent_cue_turns"] == 2
        assert b_res["greeting_cache"]["pcm24k_bytes"] > 0
        assert b_res["greeting_cache"]["audio_duration_ms"] > 200.0
        assert b_res["functional_checks"]["all_turns_produced_pcm24k"] is True
        assert b_res["functional_checks"]["notifications_dispatched"] == 3
        assert b_res["functional_checks"]["barge_in_turns_triggered"] == 1

        sm = b_res["stage_metrics"]
        assert sm["multimodal_prefill_ms"]["count"] == 4.0
        assert sm["stt_wer"]["mean"] == 0.0
        assert sm["stt_transcript_similarity"]["mean"] == 1.0
        assert sm["kv_attached_tokens"]["median"] > 0.0
        assert sm["llm_step2_post_tool_ttft_ms"]["count"] >= 3.0
        assert sm["time_to_notify_excl_silence_ms"]["count"] == 3.0
        assert sm["true_e2e_turn_incl_470ms_silence_ms"]["median"] == pytest.approx(
            sm["true_e2e_turn_excl_silence_ms"]["median"] + 470.0, abs=0.2
        )


def test_legacy_backend_transport_wyoming_and_whisper_http_roundtrip() -> None:
    """Verify LegacyBackendTransport bridges Wyoming TCP TTS/STT and whisper.cpp HTTP."""

    async def _exercise() -> None:
        # Spin up ephemeral local TCP servers speaking Wyoming STT and Wyoming TTS
        async def _handle_wyoming_stt(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            got_bytes = 0
            while True:
                line = await reader.readline()
                if not line:
                    break
                ev = json.loads(line.decode("utf-8"))
                dlen = int(ev.get("data_length") or 0)
                plen = int(ev.get("payload_length") or 0)
                if dlen:
                    await reader.readexactly(dlen)
                if plen:
                    got_bytes += len(await reader.readexactly(plen))
                if ev.get("type") == "audio-stop":
                    resp_ev = {
                        "type": "transcript",
                        "data": {"text": f"transcribed_{got_bytes}_bytes"},
                    }
                    writer.write((json.dumps(resp_ev) + "\n").encode("utf-8"))
                    await writer.drain()
                    break
            writer.close()
            await writer.wait_closed()

        async def _handle_wyoming_tts(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            line = await reader.readline()
            ev = json.loads(line.decode("utf-8"))
            assert ev["type"] == "synthesize"
            pcm_payload = b"\x10\x01" * 1200
            writer.write(b'{"type":"audio-start","data":{"rate":24000,"width":2,"channels":1}}\n')
            writer.write(
                (
                    json.dumps(
                        {
                            "type": "audio-chunk",
                            "data": {"rate": 24000, "width": 2, "channels": 1},
                            "payload_length": len(pcm_payload),
                        }
                    )
                    + "\n"
                ).encode("utf-8")
                + pcm_payload
            )
            writer.write(b'{"type":"audio-stop"}\n')
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        stt_srv = await asyncio.start_server(_handle_wyoming_stt, "127.0.0.1", 0)
        tts_srv = await asyncio.start_server(_handle_wyoming_tts, "127.0.0.1", 0)
        stt_port = stt_srv.sockets[0].getsockname()[1]
        tts_port = tts_srv.sockets[0].getsockname()[1]

        profile = BackendProfileConfig(
            name="legacy",
            llm_url="http://127.0.0.1:18021",
            speech_url="http://127.0.0.1:18020",
            llm_model_id="gemma-4-E4B-it",
            stt_model_id="wyoming-whisper",
            tts_model_id="wyoming-qwen3-tts",
            legacy_stt_mode="wyoming_tcp",
            legacy_stt_wyoming_uri=f"tcp://127.0.0.1:{stt_port}",
            legacy_tts_mode="wyoming_tcp",
            legacy_tts_wyoming_uri=f"tcp://127.0.0.1:{tts_port}",
        )
        transport = LegacyBackendTransport(profile)
        try:
            async with httpx.AsyncClient(transport=transport) as client:
                boundary = "----TestBoundary"
                body = (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="turn.pcm"\r\n\r\n'.encode()
                    + (b"\x00\x01" * 800)
                    + f"\r\n--{boundary}--\r\n".encode()
                )
                stt_resp = await client.post(
                    "http://127.0.0.1:18020/v1/audio/transcriptions",
                    content=body,
                    headers={"content-type": f"multipart/form-data; boundary={boundary}"},
                )
                assert stt_resp.status_code == 200
                assert stt_resp.json()["text"] == "transcribed_1600_bytes"

                tts_resp = await client.post(
                    "http://127.0.0.1:18020/v1/audio/speech",
                    json={"model": "qwen", "input": "Hello visitor.", "voice": "aiden"},
                )
                assert tts_resp.status_code == 200
                assert len(tts_resp.content) == 2400
        finally:
            await transport.aclose()
            stt_srv.close()
            tts_srv.close()
            await stt_srv.wait_closed()
            await tts_srv.wait_closed()

    asyncio.run(_exercise())


def test_extract_inline_tool_calls_parses_gemma4_tool_name_json_variant() -> None:
    raw = (
        '{"tool_name":"notify_occupants","parameters":{'
        '"purpose":"Package delivery requiring signature",'
        '"announcement":"A FedEx driver is at the front door needing a signature.",'
        '"urgent":false}}'
    )
    cleaned, notif, end_req = extract_inline_tool_calls(raw)
    assert cleaned == ""
    assert end_req is False
    assert notif is not None
    assert notif.purpose == "Package delivery requiring signature"

    raw_end = '{"tool_name":"end_session","parameters":{"reason":"Visitor departing"}}'
    cleaned_end, notif_end, end_req2 = extract_inline_tool_calls(raw_end)
    assert cleaned_end == ""
    assert notif_end is None
    assert end_req2 is True

    raw_truncated = '{"tool_name":"notify_occupants","parameters":{"purpose":"Urgent water leak"'
    cleaned_trunc, notif_trunc, end_trunc = extract_inline_tool_calls(raw_truncated)
    assert cleaned_trunc == ""
    assert end_trunc is False
    assert notif_trunc is not None
    assert notif_trunc.purpose == "Urgent water leak"


def test_cli_dry_run_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = tmp_path / "cli_dry_run.json"
    rc = main(
        [
            "--dry-run",
            "--backend",
            "all",
            "--power-mode-label",
            "quiet",
            "--nominal-tdp-watts",
            "55",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    captured = capsys.readouterr().out
    assert "[loom | mode=quiet]" in captured
    assert "[rocm | mode=quiet]" in captured
    assert "[legacy | mode=quiet]" in captured
