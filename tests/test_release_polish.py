from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import httpx
import pytest

import voice_watch
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.loom_engine import LoomConversationEngine
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.main import create_app
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings
from home_voice_agent.standalone_platform import StandalonePlatform

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def _dev_aec_cmd() -> str:
    return (
        f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm "
        "--stream-delay-ms {stream_delay_ms}"
    )


def test_conversation_text_redacted_in_info_logs_by_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg_default = Settings(passive_mode=True, loom_lock_path=LOCK_PATH)
    assert cfg_default.log_conversation_text is False

    async def _run() -> None:
        plat = StandalonePlatform(settings=cfg_default)
        bridge = Go2RtcBridge(
            go2rtc_base_url=cfg_default.go2rtc_base_url,
            rtsp_url=cfg_default.go2rtc_rtsp_url,
            talk_stream=cfg_default.go2rtc_talk_stream,
            passive_mode=True,
        )
        engine = LoomConversationEngine(
            settings=cfg_default,
            lock=load_loom_lock(LOCK_PATH),
        )
        orch = DoorbellOrchestrator(
            settings=cfg_default,
            ha=plat,
            loom=engine,
            go2rtc=bridge,
        )
        secret_text = "My private delivery code is 998877"
        assert orch._format_log_text(secret_text) == "<redacted chars=34 words=6>"

        cfg_opt_in = Settings(
            passive_mode=True,
            loom_lock_path=LOCK_PATH,
            log_conversation_text=True,
        )
        orch_verbose = DoorbellOrchestrator(
            settings=cfg_opt_in,
            ha=plat,
            loom=engine,
            go2rtc=bridge,
        )
        assert orch_verbose._format_log_text(secret_text) == repr(secret_text)

        await bridge.aclose()
        await engine.aclose()

    with caplog.at_level(logging.INFO, logger="home_voice_agent.orchestrator"):
        asyncio.run(_run())
    assert "998877" not in caplog.text


def test_readyz_does_not_expose_urls_or_credentials_on_success_or_failure() -> None:
    async def _run() -> None:
        cfg_ok = Settings(
            passive_mode=True,
            inference_backend="openai_compat",
            home_platform="standalone",
            stt_url="http://user:pw-secret@192.0.2.88:8000",
            llm_url="http://user:pw-secret@192.0.2.88:8001",
            tts_url="http://user:pw-secret@192.0.2.88:8002",
            aec_worker_command=_dev_aec_cmd(),
        )
        ok_transport = httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"data": [{"id": "m"}]})
        )
        app_ok = create_app(settings=cfg_ok, http_transport=ok_transport)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_ok),
                base_url="http://127.0.0.1",
            ) as client:
                resp = await client.get("/readyz")
                assert resp.status_code == 200
                text = resp.text
                assert "192.0.2.88" not in text
                assert "pw-secret" not in text
                assert "endpoints" not in resp.json()["openai_compat"]
                assert resp.json()["openai_compat"]["models"]["tts"] == "kokoro"
        finally:
            await app_ok.state.aec_pool.close()

        # Error containing URL + Bearer token MUST be scrubbed in HTTP 503 response
        fake_bearer_token = "sk-live-" + "secret-token"

        def _fail_handler(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                "Failed connecting to http://internal-user:topsecret@192.0.2.99:9999/v1/models "
                f"with Bearer {fake_bearer_token}"
            )

        app_fail = create_app(
            settings=cfg_ok,
            http_transport=httpx.MockTransport(_fail_handler),
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_fail),
                base_url="http://127.0.0.1",
            ) as client:
                resp_fail = await client.get("/readyz")
                assert resp_fail.status_code == 503
                err_text = resp_fail.json()["error"]
                assert "topsecret" not in err_text
                assert "192.0.2.99" not in err_text
                assert "sk-live-secret-token" not in err_text
                assert "ConnectError" in err_text
                assert "[REDACTED_URL]" in err_text
                assert "Bearer [REDACTED]" in err_text
        finally:
            await app_fail.state.aec_pool.close()

    asyncio.run(_run())


def test_voice_watch_token_file_and_missing_file_error(tmp_path: Path) -> None:
    tok_file = tmp_path / "event.token"
    tok_file.write_text("  file-secret-token\n", encoding="utf-8")
    assert voice_watch._resolve_token(token="ignored", token_file=str(tok_file)) == (
        "file-secret-token"
    )
    assert voice_watch._resolve_token(token="env-tok", token_file="") == "env-tok"

    help_text = voice_watch.build_parser().format_help()
    assert "--token-file" in help_text
    assert "ps" in help_text.lower()

    missing = tmp_path / "missing.token"
    rc = voice_watch.main(["--token-file", str(missing), "--recent"])
    assert rc == 1


def test_bare_tool_names_are_suppressed_and_stay_silent_detected() -> None:
    from home_voice_agent.loom_text import has_inline_stay_silent_call, sanitize_tts_text

    assert has_inline_stay_silent_call("stay_silent") is True
    assert has_inline_stay_silent_call("`stay_silent`") is True
    assert has_inline_stay_silent_call("stay_silent()") is True
    assert sanitize_tts_text("stay_silent") == ""
    assert sanitize_tts_text("`stay_silent`") == ""
    assert sanitize_tts_text("Have a great day! end_session") == "Have a great day!"
    assert sanitize_tts_text("notify_occupants") == ""
