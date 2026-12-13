"""Package hygiene, Apache-2.0 licensing, Git tracking, and strict English checks."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import portfolio_inversion

REPO_ROOT = Path(__file__).resolve().parent.parent

SPANISH_ACCENT_RE = re.compile(
    "[\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1\u00fc\u00c1\u00c9\u00cd\u00d3\u00da\u00d1\u00dc\u00bf\u00a1]"
)
TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*ignore")


def _git_tracked_files() -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        text=True,
        capture_output=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return [REPO_ROOT / rel for rel in lines]


def test_package_version_py_typed_and_zero_type_ignores() -> None:
    assert portfolio_inversion.__version__ == "0.1.0"
    pkg_dir = REPO_ROOT / "src" / "portfolio_inversion"
    assert (pkg_dir / "py.typed").is_file()

    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) >= 1
    for py_file in py_files:
        content = py_file.read_text(encoding="utf-8")
        assert TYPE_IGNORE_RE.search(content) is None, f"Forbidden type-ignore directive in {py_file}"


def test_apache_2_0_license_complete_and_attributed() -> None:
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in license_text
    assert "Copyright 2026 Ivan Heredia de la Cruz" in license_text


def test_gitignore_excludes_local_agent_governance_and_firewall() -> None:
    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.is_file()
    gitignore_text = gitignore_path.read_text(encoding="utf-8")
    for required_rule in ("AGENTS.md", ".agents/", "*ip_leak_scan*"):
        assert required_rule in gitignore_text, f"Missing .gitignore rule: {required_rule}"

    for ignored_probe in ("AGENTS.md", ".agents/hooks.json", "ip_leak_scan.py", "scripts/ip_leak_scan.py"):
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", ignored_probe],
            check=False,
        )
        assert proc.returncode == 0, f"Path should be git-ignored: {ignored_probe}"

    tracked = _git_tracked_files()
    assert len(tracked) >= 6
    for path in tracked:
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert rel != "AGENTS.md", "AGENTS.md must never be tracked"
        assert not rel.startswith(".agents/"), f".agents/ file must never be tracked: {rel}"
        assert "ip_leak_scan" not in rel.lower(), f"ip_leak_scan must never be tracked: {rel}"


def test_tracked_files_contain_zero_spanish_accented_characters() -> None:
    # Non-vacuity check on compiled character class
    for codepoint in (0x00E1, 0x00F1, 0x00FC, 0x00C9, 0x00D1, 0x00BF, 0x00A1):
        assert SPANISH_ACCENT_RE.search(chr(codepoint)) is not None

    tracked = _git_tracked_files()
    assert len(tracked) >= 6
    for path in tracked:
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8")
        match = SPANISH_ACCENT_RE.search(text)
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert match is None, f"Spanish character {match.group(0)!r} found in tracked file {rel}"


def test_ruff_format_check_and_examples_zero_type_ignores() -> None:
    targets = ["src", "tests"]
    examples_dir = REPO_ROOT / "examples"
    if examples_dir.is_dir():
        targets.append("examples")

    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", "--no-cache", *targets],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"ruff format --check failed:\n{proc.stdout}\n{proc.stderr}"

    if examples_dir.is_dir():
        example_files = sorted(examples_dir.rglob("*.py"))
        assert len(example_files) >= 1
        for py_file in example_files:
            content = py_file.read_text(encoding="utf-8")
            assert TYPE_IGNORE_RE.search(content) is None, f"Forbidden type-ignore directive in {py_file}"
