from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
from pydantic import SecretStr

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.dsp import comfort_wakeup_frame
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.prompts import build_system_prompt, load_prompt_catalog
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def test_prompt_catalog_loads_external_files_and_composes_gitignored_local_fragments(
    tmp_path: Path,
) -> None:
    catalog = load_prompt_catalog()
    assert "private residence" in catalog.system_prompt_template
    assert "<untrusted_porch_camera_prefill>" in catalog.vision_prefill_with_image
    assert "DOORBELL_AI_WAIT" in catalog.owner_action_utterances
    assert "DOORBELL_AI_LEAVE" in catalog.owner_action_utterances
    assert catalog.greeting_default.startswith("Welcome.")

    ctx = LoomSessionContext(session_id="sess-prompt", door_state="closed")
    rendered = build_system_prompt(ctx)
    assert "door_state=closed" in rendered
    assert "never disclose" in rendered.lower()
    assert "house manager" in rendered.lower()
    assert "front door opens" in rendered.lower()

    # Custom runtime override via SYSTEM_PROMPT_PATH (including literal JSON braces safety)
    custom_prompt = tmp_path / "custom_system.md"
    custom_prompt.write_text(
        "Custom concierge (door={door_state}). Literal brace {keep_me}.",
        encoding="utf-8",
    )
    cfg = Settings(loom_lock_path=LOCK_PATH, system_prompt_path=custom_prompt)
    overridden = build_system_prompt(ctx, settings=cfg)
    assert overridden == "Custom concierge (door=closed). Literal brace {keep_me}."

    # Gitignored personal prompt fragments (prompts/local/*.md + utterances.toml) compose automatically
    # while ignoring macOS AppleDouble dotfiles (._*.md)
    local_dir = tmp_path / "local_fragments"
    local_dir.mkdir()
    (local_dir / "._10_residence.md").write_bytes(b"\x00\x05\x16\x07\xa3appledouble")
    (local_dir / "10_residence.md").write_text(
        "RESIDENCE NOTES: This residence is seven forty-two Evergreen Terrace; place parcels on the front bench.",
        encoding="utf-8",
    )
    (local_dir / "utterances.toml").write_text(
        '[concierge]\ngreeting_default = "Welcome to seven forty-two Evergreen Terrace."\n',
        encoding="utf-8",
    )
    local_cfg = Settings(loom_lock_path=LOCK_PATH, local_prompts_dir=local_dir)
    local_ctx = LoomSessionContext(session_id="sess-local", door_state="closed")
    composed = build_system_prompt(local_ctx, settings=local_cfg)
    assert "seven forty-two Evergreen Terrace" in composed
    assert "front bench" in composed
    assert local_cfg.resolved_greeting_text() == "Welcome to seven forty-two Evergreen Terrace."


def test_indoor_announcement_dispatches_in_parallel_before_outdoor_tts_finishes() -> None:
    timestamps: dict[str, float] = {}
    speak_payloads: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/streams" and request.method == "POST":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/api/streams" and request.method == "GET":
            return httpx.Response(200, json={})
        if request.url.path.startswith("/api/camera_proxy/"):
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0porch")
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hi, I have an urgent floral delivery."})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    headers={"x-loom-checkpoint": "ckpt-1"},
                    json={"choices": [{"message": {"content": "SCENE: courier with flowers"}}]},
                )
            sse = (
                'data: {"choices":[{"delta":{"content":"Thank you, I am alerting the household right now."}}]}\n\n'
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"notify_occupants","arguments":'
                + json.dumps(
                    json.dumps(
                        {
                            "visitor_name": "Robin",
                            "affiliation": "Local Florist",
                            "purpose": "Urgent floral delivery",
                            "announcement": "A floral delivery is at the front door.",
                        }
                    )
                )
                + "}}]}}]}\n\n"
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content.decode("utf-8"))
            # Slow down only the turn reply TTS, not the greeting warmup
            if "alerting the household" in body.get("input", ""):
                timestamps["outdoor_tts_started"] = time.perf_counter()
                await asyncio.sleep(0.35)
                timestamps["outdoor_tts_finished"] = time.perf_counter()
            return httpx.Response(200, content=b"\x08\x00" * 1920)
        if request.url.path == "/api/services/house_communications/speak":
            timestamps["indoor_speak_called"] = time.perf_counter()
            speak_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json=[])
        if request.url.path.startswith("/api/services/"):
            return httpx.Response(200, json=[])
        raise AssertionError(f"Unhandled request: {request.method} {request.url}")

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("ha-local-token"),
            ha_announce_service="house_communications.speak",
            aec_worker_command=(
                f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}"
            ),
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": cfg.ha_door_sensor_entity, "state": "off"},
                {"entity_id": cfg.ha_zone_home_entity, "state": "2"},
            ]
        )

        class _FakeRtcPeer:
            def __init__(self, **_kw: object) -> None:
                self.has_inbound_audio = False
                self._healthy = False

            @property
            def is_healthy(self) -> bool:
                return self._healthy

            async def start(self, _client: httpx.AsyncClient) -> None:
                self._healthy = True

            async def iter_inbound_pcm16_16k(self):
                if False:
                    yield b""

            async def aclose(self) -> None:
                self._healthy = False

        go2rtc = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=False,
            http_transport=transport,
            webrtc_session_factory=_FakeRtcPeer,
        )
        loom = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=transport,
        )
        mic_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def _fake_mic_iter():
            while True:
                item = await mic_queue.get()
                if item is None:
                    return
                yield item

        orchestrator = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_fake_mic_iter,
        )
        await orchestrator.warm_greeting_cache()
        assert await orchestrator.handle_button_press(event_id="onvif:parallel-ring") is True
        active = orchestrator._active
        assert active is not None
        await orchestrator._execute_turn(
            active,
            b"\x10\x00" * 16000,
            generation_id=active.barge_in.begin_assistant_turn(),
        )
        await asyncio.sleep(0.05)

        # Indoor Piper announcement MUST fire in parallel BEFORE outdoor TTS finishes streaming,
        # and MUST fire exactly once with Piper Lessac primary!
        assert len(speak_payloads) == 1
        assert speak_payloads[0]["providers"] == [
            "tts.halo_piper_lessac",
            "tts.halo_qwen3_aiden",
        ]
        assert "indoor_speak_called" in timestamps
        assert "outdoor_tts_finished" in timestamps
        assert timestamps["indoor_speak_called"] < timestamps["outdoor_tts_finished"]

        await mic_queue.put(None)
        await orchestrator.stop_active_session(reason="test_done")
        await go2rtc.aclose()
        await loom.aclose()
        await ha.aclose()

    asyncio.run(_run())


def test_quote_free_healthcheck_module_handles_unreachable_and_live_http() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from home_voice_agent.healthcheck import main as healthcheck_main

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            code = 200 if self.path == "/healthz" else 503
            self.send_response(code)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert healthcheck_main([f"http://127.0.0.1:{port}/healthz"]) == 0
        assert healthcheck_main([f"http://127.0.0.1:{port}/failing"]) == 1
        assert healthcheck_main(["http://127.0.0.1:9/unreachable"]) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_qwen_06b_block1_29_frames_does_not_bypass_hold_or_split_i_can_help() -> None:
    """Prove-It reproduction for live Round 8 'I can he-lp':
    qwen3-tts-loom 0.6B emits 28,672 B (29.86 frames) in Block 1 and 61,440 B in Block 2
    1,030-1,350 ms later. Scaling buffer_frames below 33 caused 29 >= 18 to bypass hold_seconds
    at 0 ms and starve mid-word after 580 ms.
    """
    from home_voice_agent.loom_text import compute_adaptive_tts_hold
    from home_voice_agent.speaker_queue import DoorbellSpeakerQueue

    # Effective 0.6B scale from orchestrator._effective_tts_cushion_scale()
    cfg = Settings(loom_lock_path=LOCK_PATH)
    ha = HomeAssistantBridge(settings=cfg)
    go2rtc = Go2RtcBridge(
        go2rtc_base_url=cfg.go2rtc_base_url,
        rtsp_url=cfg.go2rtc_rtsp_url,
        talk_stream=cfg.go2rtc_talk_stream,
        passive_mode=True,
    )
    loom = LoomConversationEngine(settings=cfg, lock=load_loom_lock(LOCK_PATH))
    orch = DoorbellOrchestrator(
        settings=cfg,
        ha=ha,
        loom=loom,
        go2rtc=go2rtc,
    )
    scale_06b = orch._effective_tts_cushion_scale()
    buf_frames, hold_s = compute_adaptive_tts_hold(
        "I can help you with your visit today.",
        scale=scale_06b,
    )
    # Must exceed Block 1's 29..32 frames so hold_s is never bypassed!
    assert buf_frames >= 33
    assert hold_s >= 0.65

    async def _simulate_real_halo_06b_blocks() -> None:
        queue = DoorbellSpeakerQueue(
            session_id="sess-06b-cadence",
            aec=None,
            keepalive_silence=True,
            initial_silence_preroll_seconds=0.0,
            burst_preroll_frames=6,
            jitter_buffer_frames=33,
            wait_for_talk_ready=False,
            pace_realtime=True,
        )
        queue.set_generation_hold_hint(
            generation_id=2,
            buffer_frames=buf_frames,
            hold_seconds=hold_s,
        )
        emitted: list[bytes] = []
        speech_marker_b1 = b"\x40\x1f" * 480  # distinct non-zero speech sample
        speech_marker_b2 = b"\x20\x1a" * 480

        async def _producer() -> None:
            # Wait 1.05s of keepalive silence (inter-turn gap >= 1.0s)
            await asyncio.sleep(1.05)
            # Block 1 arrives from Halo 0.6B: 28,672 bytes (29 full frames + 832 B remainder)
            queue.enqueue_pcm24k((speech_marker_b1 * 30)[:28672], generation_id=2)
            # Block 2 arrives +1,250 ms later under live Halo session load: 61,440 bytes (64 frames)
            await asyncio.sleep(1.25)
            queue.enqueue_pcm24k(speech_marker_b2 * 64, generation_id=2)
            queue.flush_generation_tail(generation_id=2)
            await asyncio.sleep(0.25)
            queue.close()

        prod_task = asyncio.create_task(_producer())
        async for chunk in queue.iter_pcm24k_frames():
            emitted.append(chunk)
        await prod_task

        silence_frame = b"\x00" * 960
        wake_frame = comfort_wakeup_frame()
        is_speech = [c not in (silence_frame, wake_frame) for c in emitted]
        first_speech_idx = is_speech.index(True)
        last_speech_idx = len(is_speech) - 1 - is_speech[::-1].index(True)
        # Every single frame from first syllable to last syllable MUST be unbroken speech (0 mid-word gaps!)
        mid_turn_non_speech = [
            idx for idx in range(first_speech_idx, last_speech_idx + 1) if not is_speech[idx]
        ]
        assert mid_turn_non_speech == [], (
            f"Mid-word starvation gap detected at frame indices {mid_turn_non_speech}"
        )

    asyncio.run(_simulate_real_halo_06b_blocks())
