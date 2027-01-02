#!/usr/bin/env python3
"""Public repository hygiene gate for tracked or staged files.

Checks for:
- Tracked files under ``prompts/local/``
- Tracked non-example ``*.env`` files (allowing ``.env.example``), ``zones.yaml``, ``profile.yaml``
- RFC-1918 private IPv4 addresses (excluding RFC 5737 ``192.0.2.x`` documentation examples)
- ``.local`` private hostnames
- Obvious secret token patterns (GitHub PAT, ``sk-...``, long ``Bearer ...``)
- Optional custom line-separated regexes via ``--denylist-file``
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_FILENAMES: frozenset[str] = frozenset({"zones.yaml", "profile.yaml"})

CONTENT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "rfc1918_ip",
        re.compile(
            r"(?<![\d.])("
            r"192\.168\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r"|10\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r"|172\.(?:1[6-9]|2\d|3[0-1])\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r")(?![\d.])"
        ),
    ),
    (
        "dot_local_hostname",
        re.compile(
            r"(?<![A-Za-z0-9._/-])[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.local(?![A-Za-z0-9_-])"
        ),
    ),
    (
        "github_pat",
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    ),
    (
        "sk_secret_token",
        re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}"),
    ),
    (
        "macos_home_path",
        re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    ),
    (
        "linux_home_path",
        re.compile(r"/home/[A-Za-z0-9._-]+/"),
    ),
    (
        "tmp_lockfile_path",
        re.compile(r"/tmp/[A-Za-z0-9._-]+\.lock\b"),
    ),
)

_SELF_PATH = Path(__file__).resolve()


def _git_stdout(repo_root: Path, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _resolve_repo_root(explicit_root: Path | None) -> Path:
    if explicit_root is not None:
        return explicit_root.resolve()
    out = _git_stdout(Path.cwd(), "rev-parse", "--show-toplevel").decode("utf-8").strip()
    return Path(out).resolve()


def _list_paths(repo_root: Path, *, staged: bool) -> list[str]:
    if staged:
        raw = _git_stdout(repo_root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    else:
        raw = _git_stdout(repo_root, "ls-files", "-z")
    return [entry.decode("utf-8", errors="surrogateescape") for entry in raw.split(b"\0") if entry]


def _read_entry_bytes(repo_root: Path, rel_path: str, *, staged: bool) -> bytes | None:
    if staged:
        proc = subprocess.run(
            ["git", "show", f":{rel_path}"],
            cwd=repo_root,
            check=False,
            capture_output=True,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout
    full_path = repo_root / rel_path
    if not full_path.is_file():
        return None
    return full_path.read_bytes()


def _check_path_rule(rel_path: str) -> str | None:
    norm = rel_path.replace("\\", "/").lstrip("./")
    if norm == "prompts/local" or norm.startswith("prompts/local/"):
        return "tracked file under prompts/local/"
    name = Path(norm).name
    if name in FORBIDDEN_FILENAMES:
        return f"tracked private overlay file ({name})"
    if (
        name != ".env.example"
        and not name.endswith(".env.example")
        and (name == ".env" or name.endswith(".env"))
    ):
        return f"tracked non-example env file ({name})"
    return None


def _load_denylist_rules(denylist_file: Path | None) -> list[tuple[str, re.Pattern[str]]]:
    if denylist_file is None:
        return []
    rules: list[tuple[str, re.Pattern[str]]] = []
    for line_no, raw_line in enumerate(denylist_file.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rules.append((f"denylist:{line_no}", re.compile(line)))
        except re.error as exc:
            raise ValueError(f"Invalid regex at {denylist_file}:{line_no}: {exc}") from exc
    return rules


def scan_repository(
    repo_root: Path,
    *,
    staged: bool = False,
    denylist_file: Path | None = None,
) -> list[str]:
    extra_rules = _load_denylist_rules(denylist_file)
    all_rules = (*CONTENT_RULES, *extra_rules)
    findings: list[str] = []

    for rel_path in _list_paths(repo_root, staged=staged):
        path_violation = _check_path_rule(rel_path)
        if path_violation is not None:
            findings.append(f"{rel_path}: {path_violation}")
            continue

        resolved = (repo_root / rel_path).resolve()
        if resolved == _SELF_PATH:
            continue

        raw_bytes = _read_entry_bytes(repo_root, rel_path, staged=staged)
        if raw_bytes is None or b"\0" in raw_bytes:
            continue
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue

        for rule_name, pattern in all_rules:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                sample = match.group(0)
                redacted = (
                    f"{sample[:8]}...<redacted>"
                    if rule_name in {"github_pat", "sk_secret_token", "bearer_token"}
                    else sample
                )
                findings.append(f"{rel_path}:{line_no}: {rule_name} ({redacted})")
                break

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check repository files for public hygiene.")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check only staged git changes (reads blob content via 'git show :<path>').",
    )
    parser.add_argument(
        "--denylist-file",
        type=Path,
        default=None,
        help="Optional path to newline-separated regex patterns (blank and '#' lines ignored).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional git repository root (defaults to current git toplevel).",
    )
    args = parser.parse_args(argv)

    try:
        repo_root = _resolve_repo_root(args.repo_root)
        findings = scan_repository(
            repo_root,
            staged=bool(args.staged),
            denylist_file=args.denylist_file,
        )
    except Exception as exc:
        print(f"public-hygiene error: {exc}", file=sys.stderr)
        return 2

    if findings:
        print("Public hygiene violations detected:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
