"""Package hygiene, Apache-2.0 licensing, Git tracking, and strict English checks."""

from __future__ import annotations

import io
import re
import subprocess
import sys
import tokenize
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


def _contains_type_ignore_comment(source_text: str) -> bool:
    return any(
        tok.type == tokenize.COMMENT and TYPE_IGNORE_RE.search(tok.string) is not None
        for tok in tokenize.generate_tokens(io.StringIO(source_text).readline)
    )


def test_package_version_py_typed_and_zero_type_ignores() -> None:
    assert _contains_type_ignore_comment("x: int = 'bad'  # type: ignore[assignment]\n")
    assert not _contains_type_ignore_comment('prose = "0 `# type: ignore` directives"\n')

    assert portfolio_inversion.__version__ == "0.1.0"
    pkg_dir = REPO_ROOT / "src" / "portfolio_inversion"
    assert (pkg_dir / "py.typed").is_file()

    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) >= 1
    for py_file in py_files:
        content = py_file.read_text(encoding="utf-8")
        assert not _contains_type_ignore_comment(content), f"Forbidden type-ignore directive in {py_file}"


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
    for optional_dir in ("examples", "benchmarks"):
        if (REPO_ROOT / optional_dir).is_dir():
            targets.append(optional_dir)

    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", "--no-cache", *targets],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"ruff format --check failed:\n{proc.stdout}\n{proc.stderr}"

    for non_core_dir in ("examples", "benchmarks"):
        dir_path = REPO_ROOT / non_core_dir
        if dir_path.is_dir():
            py_files = sorted(dir_path.rglob("*.py"))
            assert len(py_files) >= 1
            for py_file in py_files:
                content = py_file.read_text(encoding="utf-8")
                assert not _contains_type_ignore_comment(content), f"Forbidden type-ignore directive in {py_file}"


def _extract_relative_markdown_links(md_path: Path) -> list[str]:
    fence_re = re.compile(r"^(`{3,}|~{3,})")
    inline_code_re = re.compile(r"(`+)[^\n]*?\1")
    nested_badge_re = re.compile(r"\[!\[[^\]]*\]\(([^)]+)\)\]\(([^)]+)\)")
    std_link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    active_fence: str | None = None
    rel_targets: list[str] = []
    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        m_fence = fence_re.match(stripped)
        if m_fence is not None:
            tok = m_fence.group(1)
            if active_fence is None:
                active_fence = tok
                continue
            if tok[0] == active_fence[0] and len(tok) >= len(active_fence) and stripped == tok:
                active_fence = None
                continue
        if active_fence is not None:
            continue

        clean_line = inline_code_re.sub("", raw_line)
        candidates: list[str] = []
        for m_badge in nested_badge_re.finditer(clean_line):
            candidates.extend((m_badge.group(1), m_badge.group(2)))
        remainder = nested_badge_re.sub("", clean_line)
        for m_std in std_link_re.finditer(remainder):
            candidates.append(m_std.group(1))

        for raw_tgt in candidates:
            tgt = raw_tgt.strip()
            if tgt.startswith(("http://", "https://", "mailto:", "#")):
                continue
            clean_tgt = tgt.split("#", 1)[0].strip()
            if clean_tgt:
                rel_targets.append(clean_tgt)
    return rel_targets


def test_public_showcase_citation_ci_workflow_and_markdown_links() -> None:
    notebooks = [p for p in REPO_ROOT.rglob("*.ipynb") if ".venv" not in p.parts and ".git" not in p.parts]
    assert notebooks == [], f"Jupyter notebooks are prohibited in repository: {notebooks}"

    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.is_file(), "Missing CITATION.cff"
    cff_text = cff_path.read_text(encoding="utf-8")
    for required_cff in (
        "cff-version: 1.2.0",
        'title: "dynamic-portfolio-inversion: Dynamic Convex Portfolio Weight Inversion from Aggregate Return Series"',
        'family-names: "Heredia de la Cruz"',
        'given-names: "Ivan"',
        'email: "ivheredia@gmail.com"',
        'orcid: "https://orcid.org/0000-0002-8133-6467"',
        'version: "0.1.0"',
        'license: "Apache-2.0"',
        'repository-code: "https://github.com/ivheredia/dynamic-portfolio-inversion"',
    ):
        assert required_cff in cff_text, f"Missing CITATION.cff entry: {required_cff}"

    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), "Missing .github/workflows/ci.yml"
    ci_text = ci_path.read_text(encoding="utf-8")
    for required_ci in (
        '"3.12"',
        '"3.13"',
        "ruff format --check --no-cache .",
        "ruff check --no-cache .",
        "mypy --strict src tests examples benchmarks",
        "--cov=portfolio_inversion",
        "--cov-branch",
        "--cov-fail-under=100",
        "examples/collinear_curve_benchmark.py",
        "benchmarks.run_suite --mode quick",
    ):
        assert required_ci in ci_text, f"Missing CI workflow step/clause: {required_ci}"

    readme_path = REPO_ROOT / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8")
    for required_readme in (
        "https://github.com/ivheredia/dynamic-portfolio-inversion/actions/workflows/ci.yml",
        "docs/assets/fig1_portfolio_share_vs_naive.svg",
        "docs/assets/fig2_collinearity_and_error_correlations.svg",
        "docs/assets/fig3_microstructure_crisis_and_solvers.svg",
        "## Microstructure Stress, Crisis SOCP Resilience & 4-Solver Speed",
        "docs/BENCHMARKS.md",
        "python -m benchmarks.run_suite --mode full",
    ):
        assert required_readme in readme_text, f"Missing README showcase element: {required_readme}"

    benchmarks_md_path = REPO_ROOT / "docs" / "BENCHMARKS.md"
    assert benchmarks_md_path.is_file(), "Missing docs/BENCHMARKS.md"

    readme_links = _extract_relative_markdown_links(readme_path)
    assert len(readme_links) >= 5
    for rel_link in readme_links:
        resolved = (readme_path.parent / rel_link).resolve()
        assert resolved.exists(), f"Broken relative link in README.md: {rel_link} -> {resolved}"

    bench_links = _extract_relative_markdown_links(benchmarks_md_path)
    assert len(bench_links) >= 2
    for rel_link in bench_links:
        resolved = (benchmarks_md_path.parent / rel_link).resolve()
        assert resolved.exists(), f"Broken relative link in docs/BENCHMARKS.md: {rel_link} -> {resolved}"
