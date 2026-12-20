"""Version 1 thermal CSV and data-quality contract."""

from __future__ import annotations

import csv

import pytest

from thermal_network import ThermalRun, read_thermal_csv


def _rows():
    return [
        [
            "synthetic",
            "run1",
            "calibration",
            time,
            channel,
            i,
            i + 1,
            0,
            1,
            280,
            "good",
            power,
            279,
            278,
        ]
        for time, power in [(0, 2), (1.5, 4), (3.5, 0)]
        for i, channel in enumerate(["first", "second"])
    ]


def _load(tmp_path, rows, *, columns=ThermalRun.columns):
    path = tmp_path / "test.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return read_thermal_csv(path, expected_role="calibration", expected_source="synthetic")


def test_irregular_sampling_and_raw_retention(tmp_path):
    rows = _rows()
    rows[2][9:11] = ["", "missing"]
    rows[4][9:11] = [300, "suspect"]
    rows[2], rows[3] = rows[3], rows[2]
    data = _load(tmp_path, rows)
    assert data.energy_J == 11
    assert data.run_id == "run1"
    assert len(data.observations) == 6 and len(data.usable) == 4
    assert data.observations[3].temperature_K is None
    assert data.observations[4].temperature_K == 300
    assert data.observations[2].time_s == 1.5
    assert data.observations[2].sensor == "second"
    assert data.observations[2].bounds_m == (1, 2, 0, 1)
    assert data.observations[2].shroud_K == 278
    with pytest.raises(ValueError, match="source or role"):
        read_thermal_csv(
            tmp_path / "test.csv", expected_role="calibration", expected_source="measured"
        )


@pytest.mark.parametrize(
    "index,value",
    [
        (0, "measured"),
        (1, "run2"),
        (1, ""),
        (2, "holdout"),
        (3, "nan"),
        (3, -1),
        (4, ""),
        (4, "second"),
        (5, -0.5),
        (6, 0),
        (7, 1),
        (8, "inf"),
        (9, "nan"),
        (9, -273.15),
        (9, ""),
        (10, "missing"),
        (10, "bad"),
        (11, -1),
        (11, 5),
        (12, 0),
        (12, 285),
        (13, 275),
        (13, "NaN"),
    ],
)
def test_bad_row_rejected(tmp_path, index, value):
    rows = _rows()
    rows[2][index] = value
    with pytest.raises(ValueError):
        _load(tmp_path, rows)


@pytest.mark.parametrize(
    "kind", ["empty", "short", "skip", "backward", "duplicate", "extra", "unit"]
)
def test_bad_frame_or_header(tmp_path, kind):
    rows = _rows()
    columns = list(ThermalRun.columns)
    if kind == "empty":
        rows = []
    if kind == "short":
        rows = rows[:2]
    if kind == "skip":
        rows.pop(2)
    if kind == "backward":
        rows = rows[2:] + rows[:2]
    if kind == "duplicate":
        rows.insert(1, rows[0])
    if kind == "extra":
        rows[1].append(99)
    if kind == "unit":
        columns[9] = "temperature_C"
    with pytest.raises(ValueError):
        _load(tmp_path, rows, columns=columns)
