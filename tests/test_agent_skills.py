from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / ".agents" / "skills"
EXPECTED_SKILLS = (
    "voice-agent-workflow",
    "voice-agent-benchmark",
    "voice-agent-ops",
)


def _parse_frontmatter(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path} must start with YAML frontmatter"
    end = text.find("\n---\n", 4)
    assert end != -1, f"{path} is missing closing YAML frontmatter delimiter"
    parsed = yaml.safe_load(text[4:end])
    assert isinstance(parsed, dict), f"{path} frontmatter must parse to a mapping"
    return parsed


def test_project_agent_skills_frontmatter_and_routing() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")

    for skill_name in EXPECTED_SKILLS:
        skill_path = SKILLS_DIR / skill_name / "SKILL.md"
        assert skill_path.is_file(), f"Missing expected project skill: {skill_path}"
        meta = _parse_frontmatter(skill_path)
        assert meta.get("name") == skill_name, (
            f"{skill_path} frontmatter name {meta.get('name')!r} != {skill_name!r}"
        )
        desc = meta.get("description")
        assert isinstance(desc, str), f"{skill_path} description must be a string"
        assert desc.strip(), f"{skill_path} must declare a non-empty description"
        rel_ref = f".agents/skills/{skill_name}/SKILL.md"
        assert rel_ref in agents_md, f"AGENTS.md must reference {rel_ref}"

    decisions_rel = ".agents/skills/voice-agent-workflow/decisions.md"
    assert (REPO_ROOT / decisions_rel).is_file(), f"Missing normative {decisions_rel}"
    assert decisions_rel in agents_md, f"AGENTS.md must reference {decisions_rel}"
