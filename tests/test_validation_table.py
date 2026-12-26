"""VALIDATION.md stays a well-formed table (a '|' in a result once split a cell)
and its check tells a changed result from rounding (D-054)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import update_validation  # noqa: E402


def test_every_case_row_has_eight_cells() -> None:
    rows = [
        line
        for line in (ROOT / "VALIDATION.md").read_text(encoding="utf-8").splitlines()
        if line.startswith(("| V-", "| R-", "| S-"))
    ]
    assert rows
    for line in rows:
        cells = line.split("|")[1:-1]
        case = cells[0].strip()
        expected = 3 if case.startswith("S-") else 8
        assert len(cells) == expected, f"{case}: {len(cells)} cells"


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("0.10767 K", "0.10768 K", True),
        ("0.10767 K", "0.10769 K", False),
        ("2.220e-15 (relative)", "2.331e-15 (relative)", True),
        ("6.5e-08 K", "6.7e-08 K", False),
        ("heater (58 s)", "heater (59 s)", False),
        ("at heater", "at mount", False),
        ("pass", "FAIL", False),
        ("0.0e+00 K", "1.0e-07 K", False),  # one unit of "0.0e+00" is 0.1
    ],
)
def test_same_allows_only_rounding(old: str, new: str, expected: bool) -> None:
    assert update_validation.same(old, new) is expected


@pytest.mark.parametrize(
    "tolerance,stored,message",
    [
        ("0.01", "| 0.1235 K | 0.002 K | pass |", None),
        ("0.01", "| 0.1236 K | 0.002 K | pass |", "differs from the computed values: V-x$"),
        ("0.001", "| 0.1234 K | 0.002 K | FAIL |", "^validation limits exceeded: V-x$"),
    ],
)
def test_check_compares_and_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tolerance: str,
    stored: str,
    message: str | None,
) -> None:
    table = tmp_path / "table.md"
    row = f"| V-x | case | feature | reference | {tolerance} {stored}\n"
    table.write_text(row)
    monkeypatch.setattr(update_validation, "VALIDATION", table)
    monkeypatch.setattr(update_validation, "CASES", {"V-x": lambda: ("0.1234 K", 0.002, "0.002 K")})
    if message is None:
        update_validation.main(check=True)
    else:
        with pytest.raises(SystemExit, match=message):
            update_validation.main(check=True)
    assert table.read_text() == row
