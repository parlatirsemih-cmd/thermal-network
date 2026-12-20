"""Piecewise-constant operating modes on a repeated mission timeline (D-037)."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from thermal_network.loads import LoadTable
from thermal_network.model import Model
from thermal_network.solvers import _integrate_uniform


def _positive(value: float, label: str, *, zero: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        or (not zero and value == 0)
    ):
        constraint = "non-negative" if zero else "positive"
        raise ValueError(f"{label} must be finite and {constraint}")


@dataclass(frozen=True)
class MissionMode:
    """Mode starting at start_s within a cycle. All overrides are absolute.

    Missing node entries revert to the model's q [W] or boundary T0 [K].
    electrical_w is optional total equipment draw, never added to heat.
    """

    start_s: float
    name: str
    heat_w: Mapping[str, float] = field(default_factory=dict)
    boundary_k: Mapping[str, float] = field(default_factory=dict)
    electrical_w: float | None = None

    def __post_init__(self) -> None:
        _positive(self.start_s, "start_s", zero=True)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("mode name must be non-empty")
        if self.electrical_w is not None:
            _positive(self.electrical_w, "electrical_w", zero=True)
        for label, values in (("heat_w", self.heat_w), ("boundary_k", self.boundary_k)):
            for name, value in values.items():
                _positive(value, f"{label}[{name!r}]", zero=True)
            object.__setattr__(self, label, MappingProxyType(dict(values)))


@dataclass(frozen=True)
class MissionCase:
    """One period of the timeline, repeated with continuous thermal state.

    eclipse_s contains ordered, disjoint (entry, exit) pairs in seconds.
    These events label and split the run. Supply the physical external heat
    separately with a LoadTable covering one cycle.
    """

    period_s: float
    modes: tuple[MissionMode, ...]
    eclipse_s: tuple[tuple[float, float], ...] = ()
    repeats: int = 1

    def __post_init__(self) -> None:
        _positive(self.period_s, "period_s")
        if type(self.repeats) is not int or self.repeats < 1:
            raise ValueError("repeats must be a positive integer")
        object.__setattr__(self, "modes", tuple(self.modes))
        starts = [mode.start_s for mode in self.modes]
        if (
            not starts
            or starts[0] != 0
            or any(a >= b for a, b in zip(starts, [*starts[1:], self.period_s], strict=True))
        ):
            raise ValueError("mode starts must increase strictly from zero to below period_s")
        intervals = tuple((a, b) for a, b in self.eclipse_s)
        end = 0.0
        for a, b in intervals:
            if not end <= a < b <= self.period_s:
                raise ValueError("eclipse intervals must be ordered, disjoint and within the cycle")
            end = b
        object.__setattr__(self, "eclipse_s", intervals)


@dataclass(frozen=True)
class MissionSpan:
    """Intervals [t[first], t[last]) share one mode and eclipse state.

    Both endpoints are available for diffusion temperatures. At a shared
    endpoint the boundary sample belongs to the new span.
    """

    first: int
    last: int
    cycle: int
    mode: MissionMode
    eclipse: bool


@dataclass(frozen=True)
class MissionResult:
    """Temperatures [K] in model order and input energy over all cycles.

    internal_j includes all internal node loads, even unchanged constants.
    External fluxes and exchanges with prescribed boundaries are excluded.
    electrical_wh is unknown if any interval lacks electrical input.
    """

    t: NDArray[np.float64]
    T: NDArray[np.float64]
    nodes: tuple[str, ...]
    spans: tuple[MissionSpan, ...]
    internal_j: Mapping[str, float]
    electrical_wh: float | None


def _timeline(
    case: MissionCase, loads: LoadTable | None, dt: float
) -> list[tuple[NDArray[np.float64], MissionMode, bool]]:
    starts = [m.start_s for m in case.modes]
    events = {case.period_s, *starts}
    for entry, exit_ in case.eclipse_s:
        events.update((entry, exit_))
    if loads is not None:
        times = loads.times
        events.update(float(x) for x in times[:-1][np.diff(times) == 0] if 0 < x < case.period_s)
    edges = sorted(events)
    result = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mode = case.modes[bisect_right(starts, a) - 1]
        shadow = any(lo <= a < hi for lo, hi in case.eclipse_s)
        count = math.ceil((b - a) / dt)
        grid = np.linspace(a, b, max(1, count) + 1)
        if np.any(np.diff(grid) <= 0):
            raise ValueError("time resolution cannot distinguish adjacent samples")
        result.append((grid, mode, shadow))
    return result


def solve_mission(
    model: Model, case: MissionCase, dt: float, loads: LoadTable | None = None
) -> MissionResult:
    """Integrate with nominal maximum step dt [s], landing on every switch.

    One-cycle external loads add to the internal heat and repeat unchanged.
    Final boundary values are the left limit at the end of the last cycle.
    All cycles are simulated, without assuming periodic convergence.
    """
    _positive(dt, "dt")
    for mode in case.modes:
        for boundary, values in ((True, mode.boundary_k), (False, mode.heat_w)):
            for name in values:
                try:
                    node = model.nodes[model.index(name)]
                except KeyError:
                    raise ValueError(f"unknown node {name!r} in mode {mode.name!r}") from None
                if node.boundary != boundary:
                    raise ValueError(f"wrong node type for {name!r} in mode {mode.name!r}")
    if loads is not None and (loads.t_start > 0 or loads.t_end < case.period_s):
        raise ValueError("external loads must cover one full period")
    timeline = _timeline(case, loads, dt)
    n = sum(len(grid) - 1 for grid, _, _ in timeline) * case.repeats
    t = np.empty(n + 1)
    history = np.empty((n + 1, model.n_nodes))
    spans = []
    energy = {node.name: 0.0 for node in model.nodes if not node.boundary}
    electrical: float | None = 0.0
    state = model.initial_temperatures()
    segment = copy(model)
    first = 0
    for cycle in range(case.repeats):
        for grid, mode, shadow in timeline:
            segment.nodes = [
                replace(node, T0=mode.boundary_k.get(node.name, node.T0))
                if node.boundary
                else replace(node, T0=float(state[i]), q=mode.heat_w.get(node.name, node.q))
                for i, node in enumerate(model.nodes)
            ]
            last = first + len(grid) - 1
            times = grid + cycle * case.period_s
            if grid[-1] == case.period_s:
                times[-1] = (cycle + 1) * case.period_s
            if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
                raise ValueError("cycle offset cannot represent distinct event times")
            t[first : last + 1] = times
            try:
                history[first : last + 1] = _integrate_uniform(segment, grid, loads)
            except RuntimeError as err:
                raise RuntimeError(f"cycle {cycle}, mode {mode.name!r}: {err}") from err
            state = history[last]
            spans.append(MissionSpan(first, last, cycle, mode, shadow))
            duration = float(grid[-1] - grid[0])
            for node in segment.nodes:
                if not node.boundary:
                    energy[node.name] += node.q * duration
            if electrical is None or mode.electrical_w is None:
                electrical = None
            else:
                electrical += mode.electrical_w * duration / 3600.0
            first = last
    return MissionResult(
        t,
        history,
        tuple(node.name for node in model.nodes),
        tuple(spans),
        MappingProxyType(energy),
        electrical,
    )
