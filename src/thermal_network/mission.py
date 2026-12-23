"""Operating modes and heaters on a repeated mission timeline (D-037, D-039, D-045)."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from thermal_network._checks import check_kelvin
from thermal_network.loads import LoadTable
from thermal_network.model import Model
from thermal_network.solvers import _check_emission, _integrate_uniform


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
                if label == "boundary_k":
                    check_kelvin(f"{label}[{name!r}]", value, 3, sink=True)
            object.__setattr__(self, label, MappingProxyType(dict(values)))


@dataclass(frozen=True)
class Cutoff:
    """Over-temperature switch in series with a heater, with its own sensor (D-045).

    It opens at or above open_above_k, closes again at or below close_below_k
    and starts closed. It knows nothing of the thermostat, so it also protects
    against a heater that is stuck on. The state is updated at the readings of
    its heater. A real bimetal switch reacts at once, so choose sample_s short
    enough that the temperature changes little over one sample.
    """

    sensor: str
    open_above_k: float
    close_below_k: float

    def __post_init__(self) -> None:
        for label in ("open_above_k", "close_below_k"):
            _positive(getattr(self, label), label)
        check_kelvin(f"close_below_k of {self.sensor!r}", self.close_below_k, 3)
        if self.close_below_k >= self.open_above_k:
            raise ValueError("close_below_k must be below open_above_k")

    def is_closed(self, sensor_k: float, closed: bool) -> bool:
        """New state for a sensor reading [K] and the present state."""
        if sensor_k >= self.open_above_k:
            return False
        return closed or sensor_k <= self.close_below_k


@dataclass(frozen=True)
class Heater:
    """Resistive heater on one node, switched by a sampled thermostat (D-039).

    Every sample_s seconds, counted from the start of each cycle, the
    controller reads the sensor node. It switches on at or below on_below_k,
    off at or above off_above_k and otherwise keeps its command. The command
    holds until the next reading, so temperatures can leave the band by the
    change over one sample. All electrical power becomes heat in the node.

    fault="on" or "off" models a heater stuck in that state. An optional
    cutoff interrupts the power independently of thermostat and fault.
    """

    name: str
    node: str
    sensor: str
    power_w: float
    on_below_k: float
    off_above_k: float
    sample_s: float
    initially_on: bool = False
    fault: Literal["on", "off"] | None = None
    cutoff: Cutoff | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("heater name must be non-empty")
        for label in ("power_w", "on_below_k", "off_above_k", "sample_s"):
            _positive(getattr(self, label), label)
        check_kelvin(f"on_below_k of {self.name!r}", self.on_below_k, 3)
        if self.on_below_k >= self.off_above_k:
            raise ValueError("on_below_k must be below off_above_k")
        if self.fault not in (None, "on", "off"):
            raise ValueError("fault must be None, 'on' or 'off'")
        c = self.cutoff
        if c is not None and c.sensor == self.sensor and c.open_above_k <= self.off_above_k:
            raise ValueError("the cutoff must open above off_above_k on the same sensor node")

    def command(self, sensor_k: float, on: bool) -> bool:
        """New command for a sensor reading [K] and the present command."""
        if self.fault is not None:
            return self.fault == "on"
        if sensor_k <= self.on_below_k:
            return True
        return on and sensor_k < self.off_above_k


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
    """Intervals [t[first], t[last]) share one mode, eclipse state and powered heaters.

    Both endpoints are available for diffusion temperatures. At a shared
    endpoint the boundary sample belongs to the new span.
    """

    first: int
    last: int
    cycle: int
    mode: MissionMode
    eclipse: bool
    heaters_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class MissionResult:
    """Temperatures [K] in model order and input energy over all cycles.

    internal_j includes all internal node loads, even unchanged constants.
    External fluxes, exchanges with prescribed boundaries and heaters are
    excluded. heater_j is the heat of each heater, equal to its electrical
    energy. electrical_wh covers the modes' equipment only, not the heaters,
    and is unknown if any interval lacks electrical input.
    """

    t: NDArray[np.float64]
    T: NDArray[np.float64]
    nodes: tuple[str, ...]
    spans: tuple[MissionSpan, ...]
    internal_j: Mapping[str, float]
    electrical_wh: float | None
    heaters: tuple[Heater, ...] = ()
    heater_j: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Segment:
    grid: NDArray[np.float64]
    mode: MissionMode
    eclipse: bool
    event: bool  # False if it only starts at a thermostat reading
    read: tuple[int, ...]  # heaters read at the start


def _timeline(
    case: MissionCase, loads: LoadTable | None, dt: float, heaters: tuple[Heater, ...] = ()
) -> list[_Segment]:
    starts = [m.start_s for m in case.modes]
    events = {case.period_s, *starts}
    for entry, exit_ in case.eclipse_s:
        events.update((entry, exit_))
    if loads is not None:
        times = loads.times
        events.update(float(x) for x in times[:-1][np.diff(times) == 0] if 0 < x < case.period_s)
    # Readings that coincide with an event up to rounding share its time.
    tolerance = 1e-9 * case.period_s
    edges = sorted(events)
    readings: dict[float, list[int]] = {}
    for j, heater in enumerate(heaters):
        for k in range(math.ceil(case.period_s / heater.sample_s)):
            t = k * heater.sample_s
            i = bisect_right(edges, t)
            near = min(edges[max(i - 1, 0) : i + 1], key=lambda edge: abs(edge - t))
            if abs(near - t) <= tolerance:
                t = near
            else:
                edges.insert(i, t)
            if t < case.period_s:
                readings.setdefault(t, []).append(j)
    result = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mode = case.modes[bisect_right(starts, a) - 1]
        shadow = any(lo <= a < hi for lo, hi in case.eclipse_s)
        count = math.ceil((b - a) / dt)
        grid = np.linspace(a, b, max(1, count) + 1)
        if np.any(np.diff(grid) <= 0):
            raise ValueError("time resolution cannot distinguish adjacent samples")
        result.append(_Segment(grid, mode, shadow, a in events, tuple(readings.get(a, ()))))
    return result


def solve_mission(
    model: Model,
    case: MissionCase,
    dt: float,
    loads: LoadTable | None = None,
    heaters: Iterable[Heater] = (),
) -> MissionResult:
    """Integrate with nominal maximum step dt [s], landing on every switch.

    One-cycle external loads add to the internal heat and repeat unchanged.
    Final boundary values are the left limit at the end of the last cycle.
    All cycles are simulated, without assuming periodic convergence.
    Heaters add their power to the node's heat in every mode and also split
    the steps at each thermostat reading.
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
    heaters = tuple(heaters)
    if len({h.name for h in heaters}) != len(heaters):
        raise ValueError("heater names must be unique")
    for h in heaters:
        for name in (h.node, h.sensor, *([h.cutoff.sensor] if h.cutoff else ())):
            try:
                boundary = model.nodes[model.index(name)].boundary
            except KeyError:
                raise ValueError(f"unknown node {name!r} in heater {h.name!r}") from None
            if boundary:
                raise ValueError(f"heater {h.name!r} needs diffusion nodes, {name!r} is a boundary")
        if h.sample_s > case.period_s:
            raise ValueError(f"heater {h.name!r} is not read within one cycle")
    if loads is not None and (loads.t_start > 0 or loads.t_end < case.period_s):
        raise ValueError("external loads must cover one full period")
    _check_emission(model, loads, 2)
    timeline = _timeline(case, loads, dt, heaters)
    n = sum(len(segment.grid) - 1 for segment in timeline) * case.repeats
    t = np.empty(n + 1)
    history = np.empty((n + 1, model.n_nodes))
    spans: list[MissionSpan] = []
    on = [h.initially_on for h in heaters]
    closed = [True] * len(heaters)
    heater_j = {h.name: 0.0 for h in heaters}
    energy = {node.name: 0.0 for node in model.nodes if not node.boundary}
    electrical: float | None = 0.0
    state = model.initial_temperatures()
    segment = copy(model)
    first = 0
    for cycle in range(case.repeats):
        for part in timeline:
            grid, mode = part.grid, part.mode
            for j in part.read:
                h = heaters[j]
                on[j] = h.command(float(state[model.index(h.sensor)]), on[j])
                if h.cutoff is not None:
                    reading = float(state[model.index(h.cutoff.sensor)])
                    closed[j] = h.cutoff.is_closed(reading, closed[j])
            active = [h for j, h in enumerate(heaters) if on[j] and closed[j]]
            names_on = tuple(h.name for h in active)
            base = [
                replace(node, T0=mode.boundary_k.get(node.name, node.T0))
                if node.boundary
                else replace(node, T0=float(state[i]), q=mode.heat_w.get(node.name, node.q))
                for i, node in enumerate(model.nodes)
            ]
            extra = {h.node: 0.0 for h in active}
            for h in active:
                extra[h.node] += h.power_w
            segment.nodes = [
                replace(node, q=node.q + extra[node.name]) if node.name in extra else node
                for node in base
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
            span = MissionSpan(first, last, cycle, mode, part.eclipse, names_on)
            if not part.event and spans[-1].heaters_on == names_on:
                span = replace(span, first=spans.pop().first)
            spans.append(span)
            duration = float(grid[-1] - grid[0])
            for h in active:
                heater_j[h.name] += h.power_w * duration
            for node in base:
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
        heaters,
        MappingProxyType(heater_j),
    )
