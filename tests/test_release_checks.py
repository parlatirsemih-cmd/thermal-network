"""Release metadata, docs navigation and validation status must agree."""

import importlib.util
import tomllib
from pathlib import Path

import pytest

import thermal_network

ROOT = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_version_and_changelog_agree():
    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    assert thermal_network.__version__ == version
    assert f"**v{version}**" in read("README.md")
    changelog = read("CHANGELOG.md")
    assert f"## [{version}] - " in changelog
    assert f"compare/v{version}...HEAD" in changelog


def test_theory_index():
    notes = sorted((ROOT / "docs/notes").glob("*.md"))
    assert len(notes) >= 7
    for note in notes:
        path = f"notes/{note.name}"
        assert path in read("mkdocs.yml")
        assert f"({path})" in read("docs/index.md")
        assert f"(docs/{path})" in read("README.md")


@pytest.fixture()
def updater():
    spec = importlib.util.spec_from_file_location(
        "update_validation", ROOT / "scripts/update_validation.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validation_matrix_coverage(updater):
    rows = [
        line.split("|")
        for line in read("VALIDATION.md").splitlines()
        if line.startswith(("| V-", "| R-"))
    ]
    ids = [row[1].strip() for row in rows]
    assert len(ids) == len(set(ids))
    assert set(ids) == set(updater.CASES) | {"R-01c"}
    assert all(row[8].strip() == "pass" for row in rows if row[1].strip() in updater.CASES)


@pytest.mark.parametrize("error,passes", [(0.01, True), (0.011, False), (float("nan"), False)])
def test_updater_exit_status(updater, tmp_path, error, passes):
    updater.VALIDATION = tmp_path / "table.md"
    updater.VALIDATION.write_text("| V-x | case | feature | ref | 0.01 | x | x | x |\n")
    updater.CASES = {"V-x": lambda: ("actual", error, str(error))}
    if passes:
        updater.main()
        assert "| pass |" in updater.VALIDATION.read_text()
    else:
        with pytest.raises(SystemExit, match="V-x"):
            updater.main()
        assert "| FAIL |" in updater.VALIDATION.read_text()
