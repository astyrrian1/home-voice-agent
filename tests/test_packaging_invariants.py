from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_CLOUD_PATTERNS = (
    "google-genai",
    "google.genai",
    "vertexai",
    "anthropic",
    "tts.cloud",
    "homeclaw",
)


def test_zero_cloud_sdks_or_retired_homeclaw_in_codebase() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for forbidden in (*FORBIDDEN_CLOUD_PATTERNS, "openai"):
        assert forbidden not in pyproject, (
            f"Forbidden dependency/reference {forbidden!r} in pyproject.toml"
        )

    for root_dir in (REPO_ROOT / "src", REPO_ROOT / "scripts", REPO_ROOT / "prompts"):
        for pattern in ("*.py", "*.md", "*.toml"):
            for file_path in root_dir.rglob(pattern):
                content = file_path.read_text(encoding="utf-8").lower()
                for forbidden in FORBIDDEN_CLOUD_PATTERNS:
                    assert forbidden not in content, (
                        f"Forbidden reference {forbidden!r} in {file_path}"
                    )
                if file_path.suffix == ".py":
                    assert "import openai" not in content
                    assert "from openai" not in content


def test_containerfile_quadlet_and_env_example_follow_halo_safety_invariants() -> None:
    containerfile = (REPO_ROOT / "Containerfile").read_text(encoding="utf-8")
    assert ":latest" not in containerfile
    assert "-slim-trixie" in containerfile
    assert "doorbell_webrtc_apm_worker.cc" in containerfile
    assert "webrtc-audio-processing-1" in containerfile
    assert "chown -R root:root /app" in containerfile
    assert "COPY assets ./assets" in containerfile
    assert "COPY prompts ./prompts" in containerfile
    assert "USER appuser" in containerfile
    assert "EXPOSE 8189" in containerfile

    quadlet = (REPO_ROOT / "quadlet" / "home-voice-agent.container").read_text(encoding="utf-8")
    assert ":latest" not in quadlet
    assert re.search(r"Image=localhost/home-voice-agent:\d+\.\d+\.\d+", quadlet)
    assert "Requires=halo-voice-agent-firewall.service" in quadlet
    assert "halo-voice-agent-firewall.service" in quadlet
    assert "Network=host" in quadlet
    assert "Environment=PASSIVE_MODE=" not in quadlet
    from home_voice_agent.settings import Settings

    assert Settings().passive_mode is True
    assert "LISTEN_HOST=127.0.0.1" in quadlet
    assert "ReadOnly=true" in quadlet
    assert "XDG_CACHE_HOME=/tmp" in quadlet
    assert "NoNewPrivileges=true" in quadlet
    assert "127.0.0.1:8189/readyz" in quadlet
    assert "HealthOnFailure=restart" in quadlet

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "PASSIVE_MODE=true" in env_example
    assert "LISTEN_HOST=127.0.0.1" in env_example
    assert "LISTEN_PORT=8189" in env_example
    assert "PUBLIC_BASE_URL" not in env_example
    assert "GO2RTC_TRANSPORT" not in env_example
    assert "LOOM_SPEECH_URL=http://127.0.0.1:13320" in env_example
    assert "LOOM_LLM_URL=http://127.0.0.1:13321" in env_example
    assert 'HA_LOCAL_TTS_PROVIDERS=["tts.halo_piper_lessac","tts.halo_qwen3_aiden"]' in env_example
    assert (REPO_ROOT / "assets" / "silero_vad_v5.onnx").is_file()
    assert (REPO_ROOT / "prompts" / "concierge_system.md").is_file()
    assert (REPO_ROOT / "prompts" / "vision_prefill.md").is_file()
    assert (REPO_ROOT / "prompts" / "utterances.toml").is_file()
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "LICENSE").is_file()
    assert (REPO_ROOT / "CONTRIBUTING.md").is_file()
    assert (REPO_ROOT / "SECURITY.md").is_file()
    assert (REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file()


def test_no_instance_specific_addresses_hosts_or_private_lan_ips_in_repo() -> None:
    """Ensure non-gitignored files never embed private street addresses, hostnames, or 192.168.x.x LAN maps."""
    import subprocess

    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    candidate_paths = [REPO_ROOT / rel for rel in listed.stdout.splitlines() if rel.strip()]
    assert candidate_paths, "Expected git ls-files to enumerate repository files"

    # Also verify gitignore excludes prompts/local/
    ignored_check = subprocess.run(
        ["git", "check-ignore", "-q", "prompts/local/residence.md"],
        cwd=REPO_ROOT,
        check=False,
    )
    assert ignored_check.returncode == 0, "prompts/local/ must be gitignored"

    forbidden_patterns = (
        re.compile(r"\b192\.168\.\d+\.\d+\b"),
        re.compile(r"\bsouth\s+o" + r"ng\b", re.IGNORECASE),
        re.compile(r"\b22" + r"00\s+south\b", re.IGNORECASE),
        re.compile(r"\btwenty[- ]" + r"two\s+hundred\b", re.IGNORECASE),
        re.compile(r"\basty" + r"rrian\b", re.IGNORECASE),
        re.compile(r"\bamd-" + r"halo\b", re.IGNORECASE),
        re.compile(r"pixel_" + r"11_pro", re.IGNORECASE),
        re.compile(r"qolsys_" + r"panel", re.IGNORECASE),
        re.compile(r"/Users/[A-Za-z0-9._-]+"),
        re.compile(r"/home/[A-Za-z0-9._-]+/"),
        re.compile(r"/tmp/[A-Za-z0-9._-]+\.lock\b"),
    )
    for path in candidate_paths:
        if not path.is_file() or path == Path(__file__).resolve():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in forbidden_patterns:
            match = pat.search(text)
            assert match is None, (
                f"Instance-specific identifier {match.group(0)!r} leaked in {path.relative_to(REPO_ROOT)}"
            )
