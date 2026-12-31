from __future__ import annotations

import asyncio
import json
import struct
import sys
from pathlib import Path

import httpx
from pydantic import SecretStr

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import normalize_and_pad_stt_pcm16_16k
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.prompts import build_system_prompt, load_prompt_catalog
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def test_low_amplitude_room_bleed_is_not_boosted_while_far_field_speech_is_boosted() -> None:
    # Faint indoor room bleed (peak 500) must NOT be amplified 3.5x into loud speech
    faint_bleed = struct.pack("<800h", *([500, -500] * 400))
    padded_bleed = normalize_and_pad_stt_pcm16_16k(faint_bleed)
    bleed_mid = [s for (s,) in struct.iter_unpack("<h", padded_bleed[5120:-5120])]
    assert max(abs(s) for s in bleed_mid) == 500

    # Quiet real porch speech (peak 1800) IS still boosted toward -7 dBFS
    quiet_speech = struct.pack("<800h", *([1800, -1800] * 400))
    padded_speech = normalize_and_pad_stt_pcm16_16k(quiet_speech)
    speech_mid = [s for (s,) in struct.iter_unpack("<h", padded_speech[5120:-5120])]
    assert max(abs(s) for s in speech_mid) > 4500


def test_vision_and_system_prompts_enable_post_notify_smalltalk_and_frame_observations() -> None:
    catalog = load_prompt_catalog()
    vision_lower = catalog.vision_prefill_with_image.lower()
    assert "clothing" in vision_lower or "attire" in vision_lower
    assert "weather" in vision_lower or "lighting" in vision_lower
    # Keep de-biasing invariant intact
    assert "package" not in vision_lower
    assert "uniform" not in vision_lower

    rendered_sys = build_system_prompt(LoomSessionContext(session_id="post-notify-sys"))
    sys_lower = rendered_sys.lower()
    assert "house manager" in sys_lower
    assert "automated" not in sys_lower
    assert "small talk" in sys_lower
    assert "camera view" in sys_lower or "camera frame" in sys_lower
    assert "no filler, small talk" not in sys_lower

    # Verify role="tool" continuation payload injects post_notify_smalltalk mode cue
    async def _check_tool_cue() -> None:
        captured_tool_msgs: list[dict[str, object]] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x04\x00" * 960)
            if req.url.path == "/v1/chat/completions":
                body = json.loads(req.content.decode("utf-8"))
                last_msg = body["messages"][-1]
                if last_msg["role"] == "tool":
                    captured_tool_msgs.append(json.loads(last_msg["content"]))
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"I have let them know, nice blue jacket by the way!"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"notify_occupants","arguments":'
                    + json.dumps(
                        json.dumps(
                            {
                                "purpose": "Visiting friend",
                                "announcement": "A friend is waiting at the front door.",
                            }
                        )
                    )
                    + "}}]}}]}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            return httpx.Response(200, json={})

        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="smalltalk-1")
        try:
            r1 = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Hi, stopping by to visit.",
            )
            assert r1.notification is not None
            assert captured_tool_msgs[0]["mode"] == "post_notify"
            assert "drop-off" in str(captured_tool_msgs[0]["note"]).lower()
            assert "signature" in str(captured_tool_msgs[0]["note"]).lower()

            # Second duplicate notify_occupants attempt gets already_notified_earlier status
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"",
                generation_id=2,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Still waiting out here.",
            )
            assert captured_tool_msgs[1]["status"] == "already_notified_earlier"
        finally:
            await engine.aclose()

    asyncio.run(_check_tool_cue())


def test_package_delivery_drop_and_go_prompts_and_closing_after_notify() -> None:
    catalog = load_prompt_catalog()
    rendered_sys = build_system_prompt(LoomSessionContext(session_id="pkg-drop-go"))
    sys_lower = rendered_sys.lower()
    assert "drop-and-go" in sys_lower
    assert "signature" in sys_lower
    assert "amazon" in sys_lower
    assert "end_session" in sys_lower
    note_lower = catalog.post_notify_tool_note.lower()
    assert "drop-off" in note_lower
    assert "signature" in note_lower
    assert "end_session" in note_lower

    # Live vision greeting stays neutral; Step-2 / inline-KV handle drop-and-go & urgent precedence
    async def _check_live_vision_and_closing() -> None:
        captured_user_prompts: list[str] = []
        captured_tool_msgs: list[dict[str, object]] = []
        captured_inline_tool_notes: list[str] = []
        scenario: dict[str, object] = {
            "step2_end": False,
            "urgent": False,
            "inline": False,
            "inline_end": False,
            "inline_urgent": False,
        }

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x04\x00" * 960)
            if req.url.path == "/v1/chat/completions":
                body = json.loads(req.content.decode("utf-8"))
                last_msg = body["messages"][-1]
                if isinstance(last_msg.get("content"), list):
                    for part in last_msg["content"]:
                        if part.get("type") == "text":
                            captured_user_prompts.append(part["text"])
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Hi there! May I ask your name and how I can help?"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "user" and str(last_msg.get("content") or "").startswith(
                    "[Tool result:"
                ):
                    captured_inline_tool_notes.append(str(last_msg["content"]))
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Thanks, leave it by the door and have a good one!"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "tool":
                    for msg in body["messages"]:
                        if msg.get("role") == "tool" and msg.get("name") == "notify_occupants":
                            captured_tool_msgs.append(json.loads(msg["content"]))
                    if scenario["step2_end"]:
                        sse = (
                            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"e2","function":{"name":"end_session","arguments":"{\\"reason\\":\\"package_drop_off\\"}"}}],"content":"Thanks, leave it by the door and have a good one!"}}]}\n\n'
                            b"data: [DONE]\n\n"
                        )
                    else:
                        sse = (
                            b'data: {"choices":[{"delta":{"content":"Thanks, leave it by the door and have a great day!"}}]}\n\n'
                            b"data: [DONE]\n\n"
                        )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if scenario["inline"]:
                    inline_parts = [
                        json.dumps(
                            {
                                "name": "notify_occupants",
                                "purpose": "Package delivery",
                                "urgent": bool(scenario["inline_urgent"]),
                            }
                        )
                    ]
                    if scenario["inline_end"]:
                        inline_parts.append(
                            json.dumps({"name": "end_session", "reason": "package_drop_off"})
                        )
                    raw_inline = "\n".join(inline_parts)
                    sse = (
                        "data: "
                        + json.dumps({"choices": [{"delta": {"content": raw_inline}}]})
                        + "\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                tcs = [
                    {
                        "index": 0,
                        "id": "c1",
                        "function": {
                            "name": "notify_occupants",
                            "arguments": json.dumps(
                                {
                                    "purpose": "Package delivery",
                                    "urgent": bool(scenario["urgent"]),
                                }
                            ),
                        },
                    }
                ]
                if not scenario["step2_end"]:
                    tcs.append(
                        {
                            "index": 1,
                            "id": "c2",
                            "function": {
                                "name": "end_session",
                                "arguments": json.dumps({"reason": "package_drop_off"}),
                            },
                        }
                    )
                sse = (
                    "data: " + json.dumps({"choices": [{"delta": {"tool_calls": tcs}}]}) + "\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            return httpx.Response(200, json={})

        cfg = Settings(loom_lock_path=LOCK_PATH, live_vision_greeting=True)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        try:
            # 1) Live vision greeting remains neutral (no package priming / de-biasing preserved)
            ctx1 = LoomSessionContext(session_id="pkg-live-1")
            await engine.run_live_vision_greeting(
                ctx=ctx1,
                snapshot_jpeg=b"\xff\xd8\xff\xe0test\xff\xd9",
                person_detected=True,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
            )
            assert captured_user_prompts
            vp_lower = captured_user_prompts[0].lower()
            assert "package" not in vp_lower
            assert "leave it by the door" not in vp_lower
            assert "ask their name and how you can help" in vp_lower

            # 2) Same-turn notify_occupants + end_session uses closing_after_notify mode
            r_same = await engine.run_visitor_turn(
                ctx=ctx1,
                pcm16_16k=b"",
                generation_id=2,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Got a package.",
            )
            assert r_same.notification is not None
            assert r_same.end_session_requested is True
            assert captured_tool_msgs[0]["mode"] == "closing_after_notify"
            assert "do not tell them to wait" in str(captured_tool_msgs[0]["note"]).lower()
            assert "while they wait" not in str(captured_tool_msgs[0]["note"]).lower()

            # 3) Step-2 end_session after routine package notify_occupants receives post_notify_tool_note
            scenario["step2_end"] = True
            ctx2 = LoomSessionContext(session_id="pkg-step2-1")
            r_step2 = await engine.run_visitor_turn(
                ctx=ctx2,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Amazon delivery.",
            )
            assert r_step2.notification is not None
            assert r_step2.end_session_requested is True
            assert captured_tool_msgs[-1]["mode"] == "post_notify"
            assert captured_tool_msgs[-1]["note"] == catalog.post_notify_tool_note

            # 4) urgent=True + end_session=True keeps urgent_standby precedence
            scenario["step2_end"] = False
            scenario["urgent"] = True
            ctx_urgent = LoomSessionContext(session_id="pkg-urgent-1")
            r_urgent = await engine.run_visitor_turn(
                ctx=ctx_urgent,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Emergency delivery, need help now.",
            )
            assert r_urgent.notification is not None
            assert r_urgent.notification.urgent is True
            assert r_urgent.end_session_requested is True
            assert captured_tool_msgs[-1]["mode"] == "urgent_standby"

            # 5) preserve_inline_kv=True Step-2 modes (closing_after_notify, post_notify, urgent_standby)
            scenario["urgent"] = False
            scenario["inline"] = True

            scenario["inline_end"] = True
            scenario["inline_urgent"] = False
            ctx_kv_close = LoomSessionContext(session_id="pkg-kv-close")
            r_kv_close = await engine.run_visitor_turn(
                ctx=ctx_kv_close,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Leaving a box.",
            )
            assert r_kv_close.notification is not None
            assert r_kv_close.end_session_requested is True
            assert "mode=closing_after_notify" in captured_inline_tool_notes[-1]
            assert "do not tell them to wait" in captured_inline_tool_notes[-1].lower()

            scenario["inline_end"] = False
            scenario["inline_urgent"] = False
            ctx_kv_post = LoomSessionContext(session_id="pkg-kv-post")
            r_kv_post = await engine.run_visitor_turn(
                ctx=ctx_kv_post,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Got a delivery that needs a signature.",
            )
            assert r_kv_post.notification is not None
            assert r_kv_post.end_session_requested is False
            assert "mode=post_notify" in captured_inline_tool_notes[-1]
            assert catalog.post_notify_tool_note in captured_inline_tool_notes[-1]

            scenario["inline_end"] = True
            scenario["inline_urgent"] = True
            ctx_kv_urgent = LoomSessionContext(session_id="pkg-kv-urgent")
            r_kv_urgent = await engine.run_visitor_turn(
                ctx=ctx_kv_urgent,
                pcm16_16k=b"",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Urgent medical parcel.",
            )
            assert r_kv_urgent.notification is not None
            assert r_kv_urgent.notification.urgent is True
            assert r_kv_urgent.end_session_requested is True
            assert "mode=urgent_standby" in captured_inline_tool_notes[-1]
        finally:
            await engine.aclose()

    asyncio.run(_check_live_vision_and_closing())


def test_post_notify_idle_timeout_keeps_session_open_for_owner_actions_then_auto_closes() -> None:
    async def _run() -> None:
        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/frame.jpeg":
                return httpx.Response(200, content=b"\xff\xd8\xff\xe0porch")
            if req.url.path == "/api/streams":
                return httpx.Response(200, json={})
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x05\x00" * 960)
            if req.url.path == "/v1/chat/completions":
                body = json.loads(req.content.decode("utf-8"))
                if not body.get("stream"):
                    return httpx.Response(
                        200,
                        json={
                            "choices": [
                                {
                                    "message": {
                                        "content": "SCENE: Person in red hoodie on sunny porch."
                                    }
                                }
                            ]
                        },
                    )
                last_msg = body["messages"][-1]
                if last_msg["role"] == "user" and (
                    "front door just opened" in str(last_msg.get("content")).lower()
                ):
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Looks like they are stepping out for that brisket, take care!"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "user" and (
                    "time limit reached" in str(last_msg.get("content")).lower()
                    or "session ending" in str(last_msg.get("content")).lower()
                ):
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Thanks for stopping by, have a good night!"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "tool":
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"I let them know right away."}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"cn","function":{"name":"notify_occupants","arguments":'
                    + json.dumps(
                        json.dumps(
                            {
                                "purpose": "Neighbor stopping by",
                                "announcement": "A neighbor is at the front door.",
                            }
                        )
                    )
                    + "}}]}}]}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            return httpx.Response(200, json=[])

        transport = httpx.MockTransport(_handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("local-token"),
            aec_stream_delay_ms=0,
            max_session_seconds=30.0,
            post_notify_idle_timeout_seconds=0.35,
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot([{"entity_id": cfg.ha_enabled_entity, "state": "on"}])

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
        stop_mic = False

        async def _continuous_silent_mic():
            sil = b"\x00\x00" * 640
            while not stop_mic:
                yield sil
                await asyncio.sleep(0.03)

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_continuous_silent_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        try:
            assert await orch.handle_button_press(event_id="ring-standby-1") is True
            sid = orch.active_session_id
            assert sid is not None
            orch.mark_greeting_playback_finished_for_test()

            # Trigger notify_occupants turn directly
            assert orch._active is not None
            gen2 = orch._active.barge_in.begin_assistant_turn(echo_active=False)
            await orch._execute_turn(
                orch._active, b"", gen2, override_text="Hi, neighbor visiting."
            )
            assert orch.debug_snapshot()["notified_occupants"] is True
            assert orch.active_session_id == sid

            # Owner phone action at +0.18s resets the 0.35s post-notify standby clock!
            await asyncio.sleep(0.18)
            assert orch.active_session_id == sid
            await orch.handle_owner_action(sid, "DOORBELL_AI_WAIT", "")
            await asyncio.sleep(0.18)
            assert orch.active_session_id == sid  # Still alive thanks to owner action activity!

            # Once quiet for >=0.35s after owner action finishes, standby auto-closes cleanly
            for _ in range(25):
                if orch.active_session_id is None:
                    break
                await asyncio.sleep(0.04)
            assert orch.active_session_id is None
        finally:
            stop_mic = True
            await orch.stop_active_session(reason="cleanup")
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_post_notify_proactive_smalltalk_checkin_fires_once_then_auto_closes() -> None:
    async def _run() -> None:
        stt_calls = 0
        checkin_llm_calls = 0
        notify_calls = 0

        def _handler(req: httpx.Request) -> httpx.Response:
            nonlocal stt_calls, checkin_llm_calls, notify_calls
            if req.url.path == "/api/frame.jpeg":
                return httpx.Response(200, content=b"\xff\xd8\xff\xe0porch")
            if req.url.path == "/v1/audio/transcriptions":
                stt_calls += 1
                return httpx.Response(200, json={"text": ""})
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x05\x00" * 960)
            if req.url.path == "/v1/chat/completions":
                body = json.loads(req.content.decode("utf-8"))
                if not body.get("stream"):
                    return httpx.Response(
                        200,
                        json={
                            "choices": [
                                {"message": {"content": "SCENE: Person in blue jacket indoors."}}
                            ]
                        },
                    )
                last_msg = body["messages"][-1]
                if last_msg["role"] == "user" and "waiting quietly" in str(last_msg.get("content")):
                    checkin_llm_calls += 1
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Chilly 33 degrees out tonight; staying warm?"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "tool":
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"I let them know."}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                notify_calls += 1
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"cn","function":{"name":"notify_occupants","arguments":'
                    + json.dumps(
                        json.dumps(
                            {
                                "purpose": "Neighbor stopping by",
                                "announcement": "A neighbor is at the front door.",
                            }
                        )
                    )
                    + "}}]}}]}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            return httpx.Response(200, json=[])

        transport = httpx.MockTransport(_handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("local-token"),
            aec_stream_delay_ms=0,
            max_session_seconds=30.0,
            post_notify_checkin_seconds=0.12,
            post_notify_idle_timeout_seconds=0.45,
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot([{"entity_id": cfg.ha_enabled_entity, "state": "on"}])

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
        stop_mic = False

        async def _continuous_silent_mic():
            sil = b"\x00\x00" * 640
            while not stop_mic:
                yield sil
                await asyncio.sleep(0.03)

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_continuous_silent_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        try:
            assert await orch.handle_button_press(event_id="ring-checkin-1") is True
            orch.mark_greeting_playback_finished_for_test()
            assert orch._active is not None
            gen2 = orch._active.barge_in.begin_assistant_turn(echo_active=False)
            await orch._execute_turn(
                orch._active, b"", gen2, override_text="Hi, stopping by to visit."
            )
            assert notify_calls == 1

            # Wait for proactive check-in to fire once during quiet standby
            for _ in range(25):
                if checkin_llm_calls >= 1:
                    break
                await asyncio.sleep(0.03)
            assert checkin_llm_calls == 1
            assert stt_calls == 0
            assert notify_calls == 1

            # Wait for idle auto-close and verify check-in does NOT fire a second time
            for _ in range(35):
                if orch.active_session_id is None:
                    break
                await asyncio.sleep(0.04)
            assert orch.active_session_id is None
            assert checkin_llm_calls == 1
        finally:
            stop_mic = True
            await orch.stop_active_session(reason="cleanup")
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_post_notify_idle_speaks_time_of_day_goodbye_while_door_open_skips_it() -> None:
    async def _run() -> None:
        spoken_inputs: list[str] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/frame.jpeg":
                return httpx.Response(200, content=b"\xff\xd8\xff\xe0porch")
            if req.url.path == "/v1/audio/speech":
                body = json.loads(req.content.decode("utf-8"))
                spoken_inputs.append(str(body.get("input") or ""))
                return httpx.Response(200, content=b"\x05\x00" * 480)
            if req.url.path == "/v1/chat/completions":
                body = json.loads(req.content.decode("utf-8"))
                if not body.get("stream"):
                    return httpx.Response(
                        200, json={"choices": [{"message": {"content": "SCENE: Night porch."}}]}
                    )
                last_msg = body["messages"][-1]
                if last_msg["role"] == "user" and (
                    "front door just opened" in str(last_msg.get("content")).lower()
                ):
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Looks like they are stepping out for that brisket, take care!"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "user" and (
                    "time limit reached" in str(last_msg.get("content")).lower()
                    or "session ending" in str(last_msg.get("content")).lower()
                ):
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Thanks for stopping by, have a good night!"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "tool":
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"I let them know."}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"cn","function":{"name":"notify_occupants","arguments":'
                    + json.dumps(
                        json.dumps({"purpose": "Visit", "announcement": "Visitor at door."})
                    )
                    + "}}]}}]}\n\n"
                    "data: [DONE]\n\n"
                ).encode()
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            return httpx.Response(200, json=[])

        transport = httpx.MockTransport(_handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("local-token"),
            aec_stream_delay_ms=0,
            max_session_seconds=30.0,
            post_notify_checkin_seconds=0.0,
            post_notify_idle_timeout_seconds=0.22,
            greeting_text="Welcome.",
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": cfg.ha_sun_entity, "state": "below_horizon"},
            ]
        )
        # Force night label via deterministic context
        ha.build_environment_context_note = lambda **_kw: (  # type: ignore[method-assign]
            "Local time: Saturday, Dec 26, 10:55 PM (night, sun below horizon)."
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
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        stop_mic = False

        async def _silent_mic():
            sil = b"\x00\x00" * 640
            while not stop_mic:
                yield sil
                await asyncio.sleep(0.03)

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_silent_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        try:
            assert await orch.handle_button_press(event_id="ring-gb-1") is True
            orch.mark_greeting_playback_finished_for_test()
            assert orch._active is not None
            gen2 = orch._active.barge_in.begin_assistant_turn(echo_active=False)
            await orch._execute_turn(orch._active, b"", gen2, override_text="Stopping by.")
            for _ in range(35):
                if orch.active_session_id is None:
                    break
                await asyncio.sleep(0.04)
            assert orch.active_session_id is None
            assert any("good night" in s.lower() for s in spoken_inputs)

            # Door open before any conversation stops immediately WITHOUT speaking a goodbye
            spoken_inputs.clear()
            assert await orch.handle_button_press(event_id="ring-gb-2") is True
            ha.door_open = True
            await orch.handle_door_opened()
            assert orch.active_session_id is None
            assert spoken_inputs == []

            # Door open AFTER a visitor conversation winds down gracefully with a contextual goodbye
            ha.door_open = False
            ha.door_cooldown_until_monotonic = 0.0
            spoken_inputs.clear()
            assert await orch.handle_button_press(event_id="ring-gb-3") is True
            orch.mark_greeting_playback_finished_for_test()
            assert orch._active is not None
            gen3 = orch._active.barge_in.begin_assistant_turn(echo_active=False)
            await orch._execute_turn(orch._active, b"", gen3, override_text="Dropping off brisket.")
            spoken_inputs.clear()
            ha.door_open = True
            await orch.handle_door_opened()
            assert orch.active_session_id is None
            assert any("brisket" in s.lower() for s in spoken_inputs)
        finally:
            stop_mic = True
            await orch.stop_active_session(reason="cleanup")
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_standby_checkin_suppressed_after_owner_takeover_or_hostile_alert() -> None:
    async def _run() -> None:
        checkin_calls = 0

        def _handler(req: httpx.Request) -> httpx.Response:
            nonlocal checkin_calls
            if req.url.path == "/api/frame.jpeg":
                return httpx.Response(200, content=b"\xff\xd8\xff\xe0porch")
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x05\x00" * 480)
            if req.url.path == "/v1/chat/completions":
                body = json.loads(req.content.decode("utf-8"))
                if not body.get("stream"):
                    return httpx.Response(
                        200, json={"choices": [{"message": {"content": "SCENE: Porch."}}]}
                    )
                last_msg = body["messages"][-1]
                if last_msg["role"] == "user" and "waiting quietly" in str(last_msg.get("content")):
                    checkin_calls += 1
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Clear night out there."}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if last_msg["role"] == "tool":
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"I alerted the household."}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"ct","function":{"name":"notify_occupants","arguments":'
                    + json.dumps(
                        json.dumps(
                            {
                                "purpose": "Visitor made a threat",
                                "announcement": "Urgent threat reported at the front door.",
                                "urgent": True,
                            }
                        )
                    )
                    + "}}]}}]}\n\n"
                    "data: [DONE]\n\n"
                ).encode()
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            return httpx.Response(200, json=[])

        transport = httpx.MockTransport(_handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("local-token"),
            aec_stream_delay_ms=0,
            max_session_seconds=30.0,
            post_notify_checkin_seconds=0.10,
            post_notify_idle_timeout_seconds=0.35,
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot([{"entity_id": cfg.ha_enabled_entity, "state": "on"}])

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
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        stop_mic = False

        async def _silent_mic():
            sil = b"\x00\x00" * 640
            while not stop_mic:
                yield sil
                await asyncio.sleep(0.03)

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_silent_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        try:
            # 1. Hostile/urgent notification suppresses proactive small talk
            assert await orch.handle_button_press(event_id="ring-sup-1") is True
            orch.mark_greeting_playback_finished_for_test()
            assert orch._active is not None
            gen2 = orch._active.barge_in.begin_assistant_turn(echo_active=False)
            await orch._execute_turn(orch._active, b"", gen2, override_text="Threat statement.")
            await asyncio.sleep(0.22)
            assert checkin_calls == 0
            await orch.stop_active_session(reason="done1")

            # 2. Owner takeover via written reply also suppresses proactive small talk
            assert await orch.handle_button_press(event_id="ring-sup-2") is True
            sid2 = orch.active_session_id
            assert sid2 is not None
            orch.mark_greeting_playback_finished_for_test()
            assert orch._active is not None
            orch._active.context.notified_occupants = True
            await orch.handle_owner_action(sid2, "DOORBELL_AI_REPLY", "Who is there?")
            await asyncio.sleep(0.22)
            assert checkin_calls == 0
            await orch.stop_active_session(reason="done2")
        finally:
            stop_mic = True
            await orch.stop_active_session(reason="cleanup")
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_standby_checkin_consumes_pending_camera_note_and_rolls_back_if_cancelled_unsaid() -> None:
    seen_last_user: list[str] = []
    cancel_in_stream = True

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal cancel_in_stream
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x04\x00" * 480)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            seen_last_user.append(str(body["messages"][-1].get("content")))
            sse = (
                b'data: {"choices":[{"delta":{"content":"Cold night, nice red coat!"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json={})

    async def _run() -> None:
        nonlocal cancel_in_stream
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="cue-rollback-1")
        ctx.messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Hi, dropping off flowers."},
            {"role": "assistant", "content": "Thank you, I let the household know."},
        ]
        ctx.pending_camera_note = "SCENE: Visitor in a bright red coat holding a bouquet."
        calls = 0

        def _cancel_after_entry() -> bool:
            nonlocal calls
            calls += 1
            return cancel_in_stream and calls >= 2

        try:
            # 1. Aborted mid-LLM before speaking MUST roll back synthetic user cue AND preserve pending_camera_note!
            aborted_res = await engine.run_standby_smalltalk_checkin(
                ctx=ctx,
                generation_id=2,
                is_cancelled=_cancel_after_entry,
                on_tts_pcm24k=lambda _c, _g: None,
            )
            assert aborted_res.cancelled is True
            assert ctx.messages[-1]["role"] == "assistant"
            assert "waiting quietly" not in str(ctx.messages[-1].get("content", "")).lower()
            assert (
                ctx.pending_camera_note == "SCENE: Visitor in a bright red coat holding a bouquet."
            )

            # 2. Normal check-in consumes pending_camera_note so Gemma sees the refreshed frame!
            cancel_in_stream = False
            ok_res = await engine.run_standby_smalltalk_checkin(
                ctx=ctx,
                generation_id=3,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
            )
            assert ok_res.cancelled is False
            assert ctx.pending_camera_note == ""
            assert (
                "[Updated camera note: SCENE: Visitor in a bright red coat holding a bouquet.]"
                in seen_last_user[-1]
            )
        finally:
            await engine.aclose()

    asyncio.run(_run())


def test_extract_inline_tool_calls_strips_back_to_back_pythonic_calls() -> None:
    from home_voice_agent.loom_text import extract_inline_tool_calls

    cases = [
        'Got it, thank you.\nnotify_occupants(purpose="Package delivery")\nend_session(reason="Routine package drop-off")',
        'Got it, thank you. notify_occupants(purpose="Package delivery") end_session(reason="Routine package drop-off")',
        'Got it, thank you. `notify_occupants(purpose="Package delivery")` `end_session(reason="Routine package drop-off")`',
        'Got it, thank you.\n```\nnotify_occupants(purpose="Package delivery")\nend_session(reason="Routine package drop-off")\n```',
    ]
    for raw in cases:
        reply, notif, end_req = extract_inline_tool_calls(raw, fallback_purpose="fallback")
        assert reply == "Got it, thank you.", f"Leaked text for {raw!r}: {reply!r}"
        assert notif is not None
        assert notif.purpose == "Package delivery"
        assert end_req is True


def test_snapshot_prefer_ha_proxy_ordering_and_fallback() -> None:
    async def _run() -> None:
        calls: list[str] = []

        class _FakeHa:
            async def fetch_camera_snapshot(self) -> bytes | None:
                calls.append("ha")
                return ha_result["val"]

        class _FakeBridge:
            async def fetch_snapshot_jpeg(self) -> bytes | None:
                calls.append("bridge")
                return bridge_result["val"]

            async def iter_mic_pcm16_16k(self):
                if False:
                    yield b""

        ha_result: dict[str, bytes | None] = {"val": b"ha-jpeg"}
        bridge_result: dict[str, bytes | None] = {"val": b"bridge-jpeg"}

        for prefer_ha, expected_snap, expected_calls in [
            (True, b"ha-jpeg", ["ha"]),
            (False, b"bridge-jpeg", ["bridge"]),
        ]:
            calls.clear()
            cfg = Settings(loom_lock_path=LOCK_PATH, snapshot_prefer_ha_proxy=prefer_ha)
            bridge = _FakeBridge()
            orch = DoorbellOrchestrator(
                settings=cfg,
                ha=_FakeHa(),  # type: ignore[arg-type]
                loom=object(),  # type: ignore[arg-type]
                go2rtc=bridge,  # type: ignore[arg-type]
            )
            got = await orch._fetch_session_snapshot_for_zone(bridge, orch.resolve_zone(None))
            assert got == expected_snap
            assert calls == expected_calls

        calls.clear()
        ha_result["val"] = None
        cfg = Settings(loom_lock_path=LOCK_PATH, snapshot_prefer_ha_proxy=True)
        bridge = _FakeBridge()
        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=_FakeHa(),  # type: ignore[arg-type]
            loom=object(),  # type: ignore[arg-type]
            go2rtc=bridge,  # type: ignore[arg-type]
        )
        got = await orch._fetch_session_snapshot_for_zone(bridge, orch.resolve_zone(None))
        assert got == b"bridge-jpeg"
        assert calls == ["ha", "bridge"]

    asyncio.run(_run())
