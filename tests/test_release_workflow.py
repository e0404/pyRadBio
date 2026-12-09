"""The release path of ``.github/workflows/publish.yml``: CHANGELOG extraction and job wiring.

A tag must carry its CHANGELOG section into the GitHub release, and a tag without one must fail
before anything reaches PyPI. The extraction is a bash+awk script inside the workflow, so these
tests run that very script against fixture changelogs, and check the order and gating of the jobs.
The workflow is parsed as text, by indentation: PyYAML is not a declared dependency of the
project, and the pieces needed here (a step's ``run: |`` block, a job's header lines) are simple.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "publish.yml"
STEP_NAME = "Extract the CHANGELOG section of the tag"

CHANGELOG = """\
# Changelog

## [Unreleased]

### Added

- Unreleased bullet.

## [1.2.4] - 2026-03-01

### Added

- Bullet of 1.2.4.

## [1.2.3] - 2026-02-01

### Added

- First bullet of 1.2.3.
- Second bullet of 1.2.3.

### Fixed

- Fix in 1.2.3.

## [1.2.30] - 2026-01-15

### Added

- Bullet of 1.2.30.

## [1.2.2] - 2026-01-01

### Added

- Bullet of 1.2.2.

[Unreleased]: https://example.org/compare/v1.2.4...HEAD
[1.2.3]: https://example.org/compare/v1.2.2...v1.2.3
"""

# Resolved explicitly: on Windows a bare "bash" can be the WSL launcher, which drops the env.
BASH = shutil.which("bash")
requires_bash = pytest.mark.skipif(BASH is None, reason="bash is needed")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _lines() -> list[str]:
    return WORKFLOW.read_text(encoding="utf-8").splitlines()


def _extraction_script() -> str:
    """The dedented ``run: |`` block of the extraction step."""
    lines = _lines()
    starts = [i for i, ln in enumerate(lines) if ln.strip() == f"- name: {STEP_NAME}"]
    assert len(starts) == 1, f"step {STEP_NAME!r} not found exactly once in {WORKFLOW}"
    step_indent = _indent(lines[starts[0]])
    run = next(
        (
            i
            for i in range(starts[0] + 1, len(lines))
            if lines[i].strip() == "run: |" and _indent(lines[i]) == step_indent + 2
        ),
        None,
    )
    assert run is not None, f"step {STEP_NAME!r} has no `run: |` block"
    block: list[str] = []
    for line in lines[run + 1 :]:
        if line.strip() and _indent(line) <= step_indent + 2:
            break
        block.append(line)
    body = [ln for ln in block if ln.strip()]
    assert body, "the extraction script is empty"
    width = _indent(body[0])
    return "\n".join(ln[width:] for ln in block).strip("\n") + "\n"


def _run(tmp_path: Path, tag: str, changelog: str) -> tuple[subprocess.CompletedProcess[str], str]:
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8", newline="\n")
    env = {**os.environ, "GITHUB_REF_NAME": tag}
    result = subprocess.run(
        [BASH or "bash", "-c", _extraction_script()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    notes = tmp_path / "release-notes.md"
    return result, notes.read_text(encoding="utf-8") if notes.exists() else ""


@requires_bash
def test_tag_yields_exactly_its_own_section(tmp_path: Path) -> None:
    result, notes = _run(tmp_path, "v1.2.3", CHANGELOG)
    assert result.returncode == 0, result.stdout + result.stderr
    assert notes.strip() == (
        "### Added\n\n- First bullet of 1.2.3.\n- Second bullet of 1.2.3.\n\n"
        "### Fixed\n\n- Fix in 1.2.3."
    )
    for foreign in ("1.2.4", "1.2.2", "1.2.30", "Unreleased", "https://"):
        assert foreign not in notes


@requires_bash
def test_version_prefix_does_not_match_a_longer_version(tmp_path: Path) -> None:
    result, notes = _run(tmp_path, "v1.2.3", CHANGELOG)
    assert result.returncode == 0
    assert "Bullet of 1.2.30" not in notes
    # [1.2.30] alone must not satisfy v1.2.3 either.
    only_longer = CHANGELOG.replace("## [1.2.3] ", "## [9.9.9] ")
    result, _ = _run(tmp_path, "v1.2.3", only_longer)
    assert result.returncode != 0


@requires_bash
def test_shorter_tag_does_not_match_a_longer_section(tmp_path: Path) -> None:
    # [1.2.3] exists but [1.2] does not: "## [1.2" is a prefix of "## [1.2.3]" but the closing
    # bracket is part of the match, so v1.2 must fail rather than release the 1.2.3 notes.
    result, _ = _run(tmp_path, "v1.2", CHANGELOG)
    assert result.returncode != 0
    assert "::error::" in result.stdout


@requires_bash
def test_last_section_stops_before_link_references(tmp_path: Path) -> None:
    result, notes = _run(
        tmp_path, "v1.2.3", CHANGELOG.split("## [1.2.30]")[0] + "\n[1.2.3]: https://x\n"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert notes.strip().endswith("- Fix in 1.2.3.")
    assert "[1.2.3]:" not in notes


@requires_bash
def test_tag_without_a_section_fails_with_an_error_annotation(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, "v7.7.7", CHANGELOG)
    assert result.returncode != 0
    assert "::error::" in result.stdout


@requires_bash
def test_blank_section_fails(tmp_path: Path) -> None:
    blank = "# Changelog\n\n## [3.0.0] - 2026-04-01\n\n\n## [2.0.0] - 2026-03-01\n\n- Old.\n"
    result, _ = _run(tmp_path, "v3.0.0", blank)
    assert result.returncode != 0
    assert "::error::" in result.stdout


def _job_block(name: str) -> list[str]:
    lines = _lines()
    start = lines.index(f"  {name}:")
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].strip() and _indent(lines[i]) <= 2),
        len(lines),
    )
    return lines[start:end]


def test_job_chain_and_tag_gating() -> None:
    pypi = [ln.strip() for ln in _job_block("pypi")]
    release = [ln.strip() for ln in _job_block("github-release")]
    assert "needs: build" in pypi
    assert "needs: pypi" in release
    assert "if: github.ref_type == 'tag'" in release


def test_extraction_precedes_the_dist_upload() -> None:
    build = _job_block("build")
    extract = next(i for i, ln in enumerate(build) if STEP_NAME in ln)
    dist = next(
        i
        for i, ln in enumerate(build)
        if "actions/upload-artifact" in ln and "name: dist" in build[i + 2]
    )
    assert extract < dist


def test_release_is_created_from_the_verified_tag_with_the_extracted_notes() -> None:
    text = "\n".join(_job_block("github-release"))
    assert "gh release create" in text
    assert "--verify-tag" in text
    assert "--notes-file release-notes.md" in text
