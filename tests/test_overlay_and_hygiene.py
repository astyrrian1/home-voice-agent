from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from check_public_hygiene import scan_repository
from home_voice_agent.cli import main as cli_main
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import (
    LoomConversationEngine,
    LoomSessionContext,
    OccupantNotification,
)
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.prompts import clear_prompt_catalog_cache, load_prompt_catalog
from home_voice_agent.rocm_engine import RocmConversationEngine
from home_voice_agent.rocm_lock import load_rocm_lock
from home_voice_agent.settings import Settings
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue
from home_voice_agent.zones import load_zones_config

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
ROCM_LOCK_PATH = REPO_ROOT / "locks" / "rocm-models.json"


class _DummyHome:
    def __init__(self) -> None:
        self.ai_enabled = True
        self.door_open = False
        self.occupants_home_count = 1
        self.on_door_opened: Any = None
        self.on_ai_disabled: Any = None
        self.on_button_pressed: Any = None
        self.on_owner_action: Any = None

    def is_door_cooldown_active(self) -> bool:
        return False

    def is_door_blocking_triggers(self) -> bool:
        return False

    def door_cooldown_remaining_seconds(self) -> float:
        return 0.0

    async def set_door_open(self, is_open: bool) -> None:
        self.door_open = is_open

    def set_runtime_context(self, key: str, note: str, *, ttl_seconds: float | None = None) -> None:
        del key, note, ttl_seconds

    def delete_runtime_context(self, key: str) -> bool:
        del key
        return False

    def list_runtime_context(self) -> dict[str, dict[str, Any]]:
        return {}

    def build_environment_context_note(self) -> str:
        return "Local time: Monday, 9:00 AM."

    async def fetch_camera_snapshot(self) -> bytes | None:
        return None

    async def dispatch_session_started(self, *, session_id: str, trigger_reason: str) -> None:
        del session_id, trigger_reason

    async def dispatch_live_transcript_update(
        self,
        *,
        session_id: str,
        transcript_lines: list[str],
        session_ended: bool = False,
        ended_summary: str = "",
    ) -> None:
        del session_id, transcript_lines, session_ended, ended_summary

    async def dispatch_visitor_summary(
        self,
        *,
        session_id: str,
        notification: OccupantNotification,
        transcript_lines: list[str] | None = None,
    ) -> None:
        del session_id, notification, transcript_lines

    async def dispatch_clear_session_notification(self, *, session_id: str) -> None:
        del session_id

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


class _DummyBridge:
    def __init__(self, talk_stream: str = "front_talk") -> None:
        self._talk_stream = talk_stream
        self.talk_drain_connecting = False
        self.talk_drain_failed = False

    def describe_streams(self) -> dict[str, str]:
        return {"talk_stream": self._talk_stream}

    async def iter_mic_pcm16_16k(self) -> Any:
        if False:
            yield b""

    async def ensure_talk_drain(
        self,
        session_id: str,
        *,
        epoch: int,
        on_talk_ready: Any,
        speaker_queue: DoorbellSpeakerQueue,
        request_inbound_audio: bool = True,
    ) -> bool:
        del session_id, epoch, speaker_queue, request_inbound_audio
        on_talk_ready()
        return True

    async def stop_talk_drain(self) -> None:
        pass

    async def fetch_snapshot_jpeg(self) -> bytes | None:
        return None

    async def aclose(self) -> None:
        pass


def test_overlay_dir_loads_profile_zones_and_nested_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOCAL_PROMPTS_DIR", raising=False)
    monkeypatch.delenv("ZONES_CONFIG_PATH", raising=False)
    monkeypatch.delenv("LISTEN_PORT", raising=False)
    monkeypatch.delenv("HA_BASE_URL", raising=False)
    monkeypatch.setenv("VOICE_AGENT_OVERLAY_DIR", str(tmp_path))

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "residence.md").write_text("Private house rule alpha.", encoding="utf-8")
    (prompts_dir / "utterances.toml").write_text(
        '[notifications]\nsignal_prefix = "[Gate]"\n\n'
        '[announce_tones]\nfirm = "Custom firm instruction."\n',
        encoding="utf-8",
    )
    (tmp_path / "zones.yaml").write_text(
        "zones:\n"
        "  - zone_id: front_door\n"
        "    display_name: Front Gate\n"
        "    capabilities: [announce]\n"
        "    go2rtc_talk_stream: gate_talk\n"
        "    tts_voice: ryan\n"
        "    tts_instructions: Speak clearly outdoors.\n"
        "    tts_atempo: 1.1\n"
        "    tts_supports_instructions: true\n",
        encoding="utf-8",
    )
    (tmp_path / "profile.yaml").write_text(
        "listen_port: 9123\nha_base_url: http://192.0.2.99:8123\nlocal_timezone: UTC\n",
        encoding="utf-8",
    )

    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert cfg.overlay_dir == tmp_path
    assert cfg.listen_port == 9123
    assert cfg.ha_base_url == "http://192.0.2.99:8123"
    assert cfg.local_timezone == "UTC"
    assert cfg.zones_config_path == tmp_path / "zones.yaml"
    assert cfg.local_prompts_dir == prompts_dir

    zones = load_zones_config(cfg)
    assert len(zones) == 1
    assert zones[0].tts_voice == "ryan"
    assert zones[0].tts_instructions == "Speak clearly outdoors."
    assert zones[0].tts_atempo == 1.1
    assert zones[0].tts_supports_instructions is True

    clear_prompt_catalog_cache()
    catalog = load_prompt_catalog(settings=cfg)
    assert "Private house rule alpha." in catalog.personal_prompt_fragments
    assert catalog.signal_prefix == "[Gate]"
    assert catalog.announce_tone_instructions["firm"] == "Custom firm instruction."
    assert "friendly" in catalog.announce_tone_instructions


def test_overlay_dir_direct_prompts_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LOCAL_PROMPTS_DIR", raising=False)
    monkeypatch.delenv("ZONES_CONFIG_PATH", raising=False)
    monkeypatch.setenv("VOICE_AGENT_OVERLAY_DIR", str(tmp_path))
    monkeypatch.setenv("LISTEN_PORT", "9456")

    (tmp_path / "profile.yaml").write_text(
        "listen_port: 9111\nLOCAL_TIMEZONE: America/Denver\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.md").write_text("Flat overlay note.", encoding="utf-8")

    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert cfg.listen_port == 9456
    assert cfg.local_timezone == "America/Denver"
    assert cfg.local_prompts_dir == tmp_path

    clear_prompt_catalog_cache()
    catalog = load_prompt_catalog(settings=cfg)
    assert "Flat overlay note." in catalog.personal_prompt_fragments


@pytest.mark.parametrize(
    "secret_key",
    [
        "ha_token",
        "HA_TOKEN",
        "mqtt_password",
        "frigate_mqtt_password",
        "event_api_token",
        "EVENT_API_TOKEN",
        "inference_api_key",
    ],
)
def test_profile_yaml_rejects_secret_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, secret_key: str
) -> None:
    monkeypatch.setenv("VOICE_AGENT_OVERLAY_DIR", str(tmp_path))
    (tmp_path / "profile.yaml").write_text(
        f"{secret_key}: super-secret-value\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Secret key") as exc_info:
        Settings(_env_file=None)  # type: ignore[call-arg]
    assert "super-secret-value" not in str(exc_info.value)


def test_signal_prefix_override_reaches_ha_signal_notify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/services/notify/signal"):
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=[])

    local_dir = tmp_path / "local"
    local_dir.mkdir()
    (local_dir / "utterances.toml").write_text(
        '[notifications]\nsignal_prefix = "[Side Gate]"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("LOCAL_PROMPTS_DIR", str(local_dir))
    clear_prompt_catalog_cache()

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        passive_mode=False,
        ha_token="test-token",  # type: ignore[arg-type]
        local_prompts_dir=local_dir,
        ha_signal_notify_service="notify.signal",
    )
    ha = HomeAssistantBridge(settings=cfg, http_transport=httpx.MockTransport(_handler))
    ha.ai_enabled = True
    ha.occupants_home_count = 0

    async def _run() -> None:
        try:
            await ha.dispatch_visitor_summary(
                session_id="sess-sig",
                notification=OccupantNotification(
                    visitor_name="Pat",
                    affiliation="Courier",
                    purpose="Package delivery",
                    announcement="Pat is here with a package.",
                ),
            )
        finally:
            await ha.aclose()

    asyncio.run(_run())
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["message"].startswith("[Side Gate] ")


def test_per_zone_tts_voice_and_tone_flow_through_announce_and_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tts_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/speech":
            tts_requests.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x01\x00" * 480)
        return httpx.Response(404)

    local_dir = tmp_path / "prompts"
    local_dir.mkdir()
    (local_dir / "utterances.toml").write_text(
        '[announce_tones]\nfirm = "Calm, steady gate warning."\n',
        encoding="utf-8",
    )
    (tmp_path / "zones.yaml").write_text(
        "zones:\n"
        "  - zone_id: patio\n"
        "    display_name: Patio\n"
        "    capabilities: [announce]\n"
        "    go2rtc_talk_stream: patio_talk\n"
        "    aec_stream_delay_ms: 0\n"
        "    tts_voice: ono_anna\n"
        "    tts_instructions: Warm patio default.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VOICE_AGENT_OVERLAY_DIR", str(tmp_path))
    monkeypatch.delenv("LOCAL_PROMPTS_DIR", raising=False)
    clear_prompt_catalog_cache()

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        passive_mode=False,
        loom_lock_path=LOCK_PATH,
        loom_tts_voice="aiden",
    )
    lock = load_loom_lock(LOCK_PATH)
    engine = LoomConversationEngine(
        settings=cfg,
        lock=lock,
        http_transport=httpx.MockTransport(_handler),
    )
    rocm_engine = RocmConversationEngine(
        settings=cfg,
        lock=load_rocm_lock(ROCM_LOCK_PATH),
        http_transport=httpx.MockTransport(_handler),
    )
    orch = DoorbellOrchestrator(
        settings=cfg,
        ha=_DummyHome(),
        loom=engine,
        go2rtc=_DummyBridge("patio_talk"),
    )

    async def _run() -> None:
        try:
            # Tone instruction overrides zone default, while zone tts_voice still applies.
            res1 = await orch.announce(
                zone_id="patio",
                mode="verbatim",
                text="Please step back.",
                tone="firm",
            )
            assert res1.ok

            # When caller passes no explicit instructions or tone, zone tts_instructions applies.
            res2 = await orch.announce(
                zone_id="patio",
                mode="verbatim",
                text="Dinner is ready.",
                tone="neutral",
            )
            assert res2.ok

            # ROCm engine also honors voice_override & supports_instructions_override.
            ok_rocm = await rocm_engine.stream_tts_clause(
                "Hello patio.",
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _b, _g: None,
                voice_override="serena",
                supports_instructions_override=False,
            )
            assert ok_rocm

            # Active session context preserves zone tts_voice override.
            ctx = LoomSessionContext(session_id="s1", tts_voice="dylan")
            assert ctx.tts_voice == "dylan"
        finally:
            await engine.aclose()
            await rocm_engine.aclose()

    asyncio.run(_run())
    assert tts_requests[0]["voice"] == "ono_anna"
    assert tts_requests[0]["instructions"] == "Calm, steady gate warning."
    assert tts_requests[1]["voice"] == "ono_anna"
    assert tts_requests[1]["instructions"] == "Warm patio default."
    assert tts_requests[2]["voice"] == "serena"
    assert "instructions" not in tts_requests[2]


def test_config_check_cli_redacts_secrets_and_urls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_ha = "ha-super-secret-token-xyz"
    secret_rtsp = "rtsp-pass-123"
    monkeypatch.setenv("VOICE_AGENT_OVERLAY_DIR", str(tmp_path))
    monkeypatch.setenv("HA_TOKEN", secret_ha)
    monkeypatch.setenv("GO2RTC_RTSP_URL", f"rtsp://admin:{secret_rtsp}@192.0.2.20:8554/front?audio")
    monkeypatch.delenv("LOCAL_PROMPTS_DIR", raising=False)

    (tmp_path / "profile.yaml").write_text("listen_port: 8199\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["config-check"])
    assert exc_info.value.code == 0

    out = capsys.readouterr().out
    assert secret_ha not in out
    assert secret_rtsp not in out
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["listen_port"] == 8199
    assert payload["secrets_configured"]["ha_token"] is True
    assert payload["urls"]["go2rtc_rtsp_url"] == "rtsp://***:***@192.0.2.20:8554/front"


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)


def test_check_public_hygiene_catches_violations_and_passes_clean(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / ".env.example").write_text(
        "GO2RTC_BASE_URL=http://192.0.2.20:1984\nHA_BASE_URL=http://192.0.2.30:8123\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("Clean documentation using 192.0.2.10.\n", encoding="utf-8")
    subprocess.run(["git", "add", ".env.example", "README.md"], cwd=tmp_path, check=True)
    assert scan_repository(tmp_path) == []

    # Now introduce violations
    (tmp_path / "secret.env").write_text("FOO=bar\n", encoding="utf-8")
    (tmp_path / "zones.yaml").write_text("zones: []\n", encoding="utf-8")
    (tmp_path / "leak.txt").write_text(
        "ip=192." + "168.1.50\n"
        "host=myhome." + "local\n"
        "tok=" + "ghp_" + "A" * 24 + "\n"
        "custom=MapleStreetPrivate\n",
        encoding="utf-8",
    )
    denylist = tmp_path / "deny.txt"
    denylist.write_text("# comment\n\nMapleStreetPrivate\n", encoding="utf-8")
    subprocess.run(["git", "add", "secret.env", "zones.yaml", "leak.txt"], cwd=tmp_path, check=True)

    findings = scan_repository(tmp_path, denylist_file=denylist)
    joined = "\n".join(findings)
    assert "secret.env" in joined
    assert "zones.yaml" in joined
    assert "rfc1918_ip" in joined
    assert "dot_local_hostname" in joined
    assert "github_pat" in joined
    assert "denylist:3" in joined
    assert "A" * 24 not in joined  # secret token redacted

    # Verify --staged reads index blob rather than unstaged working tree edit
    (tmp_path / "README.md").write_text("unstaged 10." + "0.0.5\n", encoding="utf-8")
    staged_findings = scan_repository(tmp_path, staged=True)
    assert not any("README.md" in item for item in staged_findings)
