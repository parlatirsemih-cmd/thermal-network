"""VALIDATION.md stays a well-formed table (a '|' in a result once split a cell)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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
