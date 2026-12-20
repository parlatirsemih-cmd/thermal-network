"""Read synchronised plate observations in the version 1 CSV format (D-034)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import ClassVar, Literal

Role = Literal["calibration", "holdout"]
Source = Literal["synthetic", "measured"]


@dataclass(frozen=True)
class Observation:
    """One area-averaged channel. Bounds are (x0, x1, y0, y1) in metres."""

    time_s: float
    sensor: str
    bounds_m: tuple[float, float, float, float]
    temperature_K: float | None
    quality: str
    heater_W: float
    mount_K: float
    shroud_K: float


@dataclass(frozen=True)
class ThermalRun:
    """A single run, in file order. Samples flagged suspect retain their raw value."""

    source: Source
    run_id: str
    role: Role
    observations: tuple[Observation, ...]

    columns: ClassVar[tuple[str, ...]] = (
        "source",
        "run_id",
        "role",
        "time_s",
        "sensor",
        "x0_m",
        "x1_m",
        "y0_m",
        "y1_m",
        "temperature_K",
        "quality",
        "heater_W",
        "mount_K",
        "shroud_K",
    )

    @property
    def usable(self) -> tuple[Observation, ...]:
        """Only rows explicitly marked good. No interpolation or offset correction."""
        return tuple(r for r in self.observations if r.quality == "good")

    @property
    def energy_J(self) -> float:
        """Left-held power integrated from the first to last timestamp."""
        previous = self.observations[0]
        energy = 0.0
        for row in self.observations[1:]:
            energy += previous.heater_W * (row.time_s - previous.time_s)
            previous = row
        return energy


def _number(text: str, name: str) -> float:
    x = float(text)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def _observation(fields: list[str]) -> Observation:
    _, _, _, t, sensor, x0, x1, y0, y1, temp, flag, power, mount, shroud = fields
    if not sensor or sensor.strip() != sensor:
        raise ValueError("invalid sensor name")
    rect = (_number(x0, "x0"), _number(x1, "x1"), _number(y0, "y0"), _number(y1, "y1"))
    if rect[0] >= rect[1] or rect[2] >= rect[3]:
        raise ValueError("expected positive patch dimensions")
    if flag not in ("good", "missing", "suspect"):
        raise ValueError("unknown quality flag")
    if (flag == "missing") != (temp == ""):
        raise ValueError("only missing readings must have a blank temperature")
    value = None if temp == "" else _number(temp, "temperature")
    row = Observation(
        _number(t, "time_s"),
        sensor,
        rect,
        value,
        flag,
        _number(power, "heater_W"),
        _number(mount, "mount_K"),
        _number(shroud, "shroud_K"),
    )
    if row.time_s < 0 or row.heater_W < 0:
        raise ValueError("negative elapsed time or heater power")
    if row.mount_K <= 0 or row.shroud_K <= 0 or (value is not None and value <= 0):
        raise ValueError("all temperatures must be positive kelvin")
    return row


def _check_frames(rows: list[Observation]) -> None:
    sensors: dict[str, tuple[float, float, float, float]] = {}
    last = -1.0
    for t, group in groupby(rows, lambda row: row.time_s):
        if t <= last:
            raise ValueError(f"out-of-order timestamp {t} s")
        frame = list(group)
        patches = {r.sensor: r.bounds_m for r in frame}
        if len(patches) != len(frame):
            raise ValueError(f"duplicate sensor at {t} s")
        if last < 0:
            sensors = patches
        if patches != sensors:
            raise ValueError(f"sensor set or location changed at {t} s, mark dropouts missing")
        if len({(r.heater_W, r.mount_K, r.shroud_K) for r in frame}) != 1:
            raise ValueError(f"inconsistent power or boundaries at {t} s")
        last = t
    if not rows or rows[0].time_s == last:
        raise ValueError("at least two timestamps required")


def read_thermal_csv(
    path: str | Path, *, expected_role: Role, expected_source: Source
) -> ThermalRun:
    """Load one explicitly selected run. Reject mixed roles, sources and run IDs.

    Version 1 accepts elapsed seconds, watts, metres and absolute kelvin
    only. All sensors must be present at each timestamp. Gaps within a
    channel require an explicit missing row. Sampling may be irregular.
    Heater power is held to the next timestamp. See D-034 for the schema.
    """
    if expected_role not in ("calibration", "holdout") or expected_source not in (
        "synthetic",
        "measured",
    ):
        raise ValueError("unknown expected role or source")
    rows = []
    run_id = None
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            if tuple(next(reader, ())) != ThermalRun.columns:
                raise ValueError("unexpected CSV header, column order or units")
            for fields in reader:
                if len(fields) != len(ThermalRun.columns):
                    raise ValueError("wrong number of columns")
                if fields[0] != expected_source or fields[2] != expected_role:
                    raise ValueError("unexpected source or role")
                if run_id is None:
                    run_id = fields[1]
                if not run_id or run_id.strip() != run_id or fields[1] != run_id:
                    raise ValueError("empty, malformed or mixed run ID")
                rows.append(_observation(fields))
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    if run_id is None:
        raise ValueError("empty thermal run")
    _check_frames(rows)
    return ThermalRun(expected_source, run_id, expected_role, tuple(rows))
