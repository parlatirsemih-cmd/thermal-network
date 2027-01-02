"""Heat accounting and distance from the periodic state of a mission run (D-038)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from thermal_network.loads import LoadTable
from thermal_network.mission import MissionResult, MissionSpan
from thermal_network.model import Model
from thermal_network.solvers import SIGMA, TRANSIENT_TOL, _check_paths_to_boundary, _Links

Matrix = NDArray[np.float64]

BALANCE_TOL: float = 1e-6
"""Largest accepted node imbalance, relative to heat handled by that node (D-038)."""

MIN_DECAY: float = 1e-10
"""Smallest singular value of I - M that periodic_error can resolve (D-038)."""

DISTANCE_MAX_ITER: int = 50
"""Iterations allowed for the exact distance from the periodic state (D-043)."""

DISTANCE_TOL: float = 1e-6
"""Relative change of that distance at which the iteration stops (D-043)."""


@dataclass(frozen=True)
class NodeHeat:
    """Heat into one diffusion node over a cycle [J]. Positive values warm the node."""

    internal_j: float
    external_j: float
    conduction_j: float
    radiation_j: float
    stored_j: float
    heater_j: float = 0.0

    @property
    def residual_j(self) -> float:
        """Inputs minus storage. Zero up to rounding and the Newton tolerance."""
        loads = (self.internal_j, self.external_j, self.heater_j)
        return math.fsum((*loads, self.conduction_j, self.radiation_j, -self.stored_j))


@dataclass(frozen=True)
class LinkHeat:
    """Net heat through one link over a cycle [J], positive from a to b."""

    a: str
    b: str
    kind: Literal["conduction", "radiation"]
    heat_j: float


@dataclass(frozen=True)
class HeatFlows:
    """Integrated heat flows of one cycle.

    boundary_j is the heat each boundary node absorbs. links keeps the model's
    order, conductors first. A link of an enclosure carries the net exchange
    including reflections, not only the direct view. heater_j is the heat, and
    so the electrical energy, of each heater.
    """

    duration_s: float
    nodes: Mapping[str, NodeHeat]
    boundary_j: Mapping[str, float]
    links: tuple[LinkHeat, ...]
    heater_j: Mapping[str, float]


def _cycle(model: Model, result: MissionResult, cycle: int) -> list[MissionSpan]:
    if result.nodes != tuple(n.name for n in model.nodes):
        raise ValueError("the result belongs to a model with other nodes")
    count = result.spans[-1].cycle + 1
    if not -count <= cycle < count:
        raise ValueError(f"cycle {cycle} is outside a run of {count} cycles")
    return [s for s in result.spans if s.cycle == cycle % count]


def heat_flows(
    model: Model, result: MissionResult, loads: LoadTable | None = None, cycle: int = -1
) -> HeatFlows:
    """Integrate every heat flow over one cycle of ``solve_mission`` (default: the last).

    Pass the model and loads of the run. Flows are evaluated at the end of
    each time step and multiplied by its length, as backward Euler does, so
    storage and flows agree at any step size. The energies themselves carry
    the first-order time error of the temperatures.

    Raises:
        ValueError: If the nodes or cycle do not match the run, or if a node's
            balance does not close, e.g. because the loads were left out.
    """
    spans = _cycle(model, result, cycle)
    n = model.n_nodes
    internal, conduction, radiation = np.zeros(n), np.zeros(n), np.zeros(n)
    links = [
        [(model.index(c.a), model.index(c.b), c.G) for c in model.conductors],
        [(model.index(r.a), model.index(r.b), SIGMA * r.R) for r in model.radiative_links],
    ]
    energy = [np.zeros(len(group)) for group in links]
    # Accumulate before cancellation. An unrelated high-power node must not
    # set the tolerance for a small sensor. Keep the numerical floor separate.
    throughput = np.zeros(n)
    rounding = np.zeros(n)
    heating = np.zeros(n)
    heater_j = {heater.name: 0.0 for heater in result.heaters}
    for span in spans:
        h = np.diff(result.t[span.first : span.last + 1])
        T = result.T[span.first + 1 : span.last + 1].copy()
        for i, node in enumerate(model.nodes):
            if node.boundary:
                # The sample shared with the next span holds the next boundary value.
                T[:, i] = span.mode.boundary_k.get(node.name, node.T0)
            else:
                supplied = span.mode.heat_w.get(node.name, node.q) * h.sum()
                internal[i] += supplied
                throughput[i] += abs(supplied)
        for heater in result.heaters:
            if heater.name in span.heaters_on:
                i, heat = model.index(heater.node), heater.power_w * float(h.sum())
                heater_j[heater.name] += heat
                heating[i] += heat
                throughput[i] += heat
        for group, total, potential in zip(links, energy, (T, T**4), strict=True):
            for k, (a, b, factor) in enumerate(group):
                delta = potential[:, a] - potential[:, b]
                total[k] += factor * float(h @ delta)
                gross = factor * float(h @ np.abs(delta))
                # Subtraction of nearly equal temperatures or fourth powers.
                size = factor * float(h @ (potential[:, a] + potential[:, b]))
                for i in (a, b):
                    throughput[i] += gross
                    rounding[i] += 16 * np.finfo(float).eps * size
    for group, total, net in zip(links, energy, (conduction, radiation), strict=True):
        for (a, b, _), heat in zip(group, total, strict=True):
            net[a] -= heat
            net[b] += heat

    external = np.zeros(n)
    if loads is not None:
        # Every cycle reads the table from zero (D-037).
        period = float(result.t[max(s.last for s in result.spans if s.cycle == 0)])
        for name, mean in zip(loads.names, loads.mean(0.0, period), strict=True):
            external[model.index(name)] = mean * period

    start, end = result.T[spans[0].first], result.T[spans[-1].last]
    nodes, boundaries = {}, {}
    for i, node in enumerate(model.nodes):
        if node.boundary:
            boundaries[node.name] = float(conduction[i] + radiation[i])
        else:
            stored = node.capacitance * float(end[i] - start[i])
            values = (internal[i], external[i], conduction[i], radiation[i], stored, heating[i])
            nodes[node.name] = NodeHeat(*map(float, values))
    for name, item in nodes.items():
        i = model.index(name)
        scale = throughput[i] + abs(item.external_j) + abs(item.stored_j)
        floor = rounding[i] + 1e-11 * model.nodes[i].capacitance * max(start[i], end[i])
        if abs(item.residual_j) > BALANCE_TOL * scale + floor:
            raise ValueError(
                f"heat balance of node {name!r} is off by {item.residual_j:.4g} J: "
                "pass the same model and loads as in solve_mission"
            )
    return HeatFlows(
        float(result.t[spans[-1].last] - result.t[spans[0].first]),
        MappingProxyType(nodes),
        MappingProxyType(boundaries),
        tuple(
            [
                LinkHeat(c.a, c.b, "conduction", float(q))
                for c, q in zip(model.conductors, energy[0], strict=True)
            ]
            + [
                LinkHeat(r.a, r.b, "radiation", float(q))
                for r, q in zip(model.radiative_links, energy[1], strict=True)
            ]
        ),
        MappingProxyType(heater_j),
    )


def _repeats(result: MissionResult) -> bool:
    """Whether the last two cycles switch the heaters alike. True if none can switch."""
    if all(h.fault == "off" or (h.fault == "on" and h.cutoff is None) for h in result.heaters):
        return True
    last = result.spans[-1].cycle
    patterns = []
    for cycle in (last, last - 1):
        spans = [s for s in result.spans if s.cycle == cycle]
        patterns.append([(s.first - spans[0].first, s.heaters_on) for s in spans])
    return patterns[0] == patterns[1]


def _cycle_map(model: Model, result: MissionResult, first: int, last: int) -> Matrix:
    """What the linearised steps between two samples leave of a temperature error."""
    free = ~model.boundary_mask()
    C = model.capacitances()[free]
    links, block = _Links(model), np.ix_(free, free)
    M = np.eye(len(C))
    for k in range(first + 1, last + 1):
        C_over_h = C / (result.t[k] - result.t[k - 1])
        A = np.diag(C_over_h) - links.jacobian(result.T[k])[block]
        M = np.linalg.solve(A, C_over_h[:, None] * M)
    return M


def periodic_error(model: Model, result: MissionResult) -> dict[str, float]:
    """Estimated distance of the last cycle from the periodic state [K], per node.

    Returns T_periodic - T at the start of the last cycle for every diffusion
    node. The change over a cycle is not this distance: a slow node that
    keeps the fraction r of an error per cycle changes by only (1 - r) of it.
    The estimate solves (I - M) e = T_end - T_start with M the product of the
    linearised time steps, exact for a network without radiation and first
    order in e otherwise. Reject an estimate with negative temperatures at the
    sampled times. With conduction alone it is the exact periodic solution. For
    nonlinear models a valid estimate cannot establish existence or physical
    feasibility.

    With heaters the estimate keeps the switching times of the last cycle. It
    needs two cycles with the same pattern, otherwise the run is not periodic.

    Raises:
        ValueError: If the last two cycles switch the heaters differently, if
            the nodes do not match the run or a diffusion node has
            no path to a boundary, some nodes change too little over a cycle
            to resolve the distance, or the estimated periodic state drops
            below zero kelvin.
    """
    spans = _cycle(model, result, -1)
    if not _repeats(result):
        raise ValueError(
            "the heaters switched differently in the last two cycles: run more cycles. "
            "If the pattern never repeats, compare averages over several cycles"
        )
    _check_paths_to_boundary(model)
    free = ~model.boundary_mask()
    names = [n.name for n in model.nodes if not n.boundary]
    if not names:
        return {}
    block = np.ix_(free, free)
    C = model.capacitances()[free]
    first, last = spans[0].first, spans[-1].last
    M = _cycle_map(model, result, first, last)
    change = (result.T[last] - result.T[first])[free]
    system = np.eye(len(names)) - M
    # A pure radiative node resting at 0 K has zero differential conductance.
    # Its cycle already repeats. Only pin such nodes when they are uncoupled
    # from all others, so no change elsewhere is silently discarded.
    zero = np.all(result.T[first : last + 1, free] == 0.0, axis=0)
    if not np.any(system[np.ix_(zero, ~zero)]) and not np.any(system[np.ix_(~zero, zero)]):
        system[np.ix_(zero, zero)] = np.eye(int(zero.sum()))
    decay = float(np.linalg.svd(system, compute_uv=False)[-1])
    if decay < MIN_DECAY:
        raise ValueError(
            "singular periodic estimate: some nodes change too little over one cycle to "
            "resolve their distance, check time scales and coupling"
        )
    error = np.linalg.solve(system, change)

    if np.any(error < 0):
        # A small difference evolves homogeneously under identical forcing.
        # Check intermediate samples too, since heating can follow cooling.
        # Slow decay amplifies the rounding of the temperatures by 1 / decay.
        peak = float(result.T[first : last + 1, free].max())
        rounding = 8 * np.finfo(float).eps * peak * (last - first) / decay
        correction = error
        links = _Links(model)
        for k in range(first, last + 1):
            if k > first:
                C_over_h = C / (result.t[k] - result.t[k - 1])
                A = np.diag(C_over_h) - links.jacobian(result.T[k])[block]
                correction = np.linalg.solve(A, C_over_h * correction)
            predicted = result.T[k, free] + correction
            if np.any(predicted < -TRANSIENT_TOL - rounding):
                idx = int(np.argmin(predicted))
                kind, advice = "solution", "check the loads"
                if model.radiative_links:
                    kind, advice = "estimate", "run more cycles or check the loads"
                raise ValueError(
                    f"periodic {kind} below 0 K at node {names[idx]!r}, "
                    f"t={result.t[k] - result.t[first]:.8g} s: {predicted[idx]:.8g} K, {advice}"
                )
    return dict(zip(names, map(float, error), strict=True))


def _periodic_distance(model: Model, result: MissionResult) -> float:
    """Largest distance of the last cycle from the periodic state [K], over nodes and times.

    Both cycles see the same loads, so the loads drop out of the difference d:
    C (d_k - d_(k-1)) / h = flow(T_k + d_k) - flow(T_k). Since (T + d)^4 - T^4 = 4 S^3 d,
    this is the linearised step with the Jacobian at S instead of T. S depends on d, so
    repeat both until d stays. The first pass is the estimate of ``periodic_error``.

    Returns infinity if d does not settle. A run without a periodic state raises the
    ValueError of ``periodic_error``.
    """
    periodic_error(model, result)  # rejects a run without a periodic state
    spans = _cycle(model, result, -1)
    cycle = slice(spans[0].first, spans[-1].last + 1)
    t, T = result.t[cycle], result.T[cycle]
    free = ~model.boundary_mask()
    links, block = _Links(model), np.ix_(free, free)
    C = model.capacitances()[free]
    d = np.zeros_like(T)
    for _ in range(DISTANCE_MAX_ITER):
        S = np.cbrt((2.0 * T + d) * (T**2 + (T + d) ** 2) / 4.0)
        M = _cycle_map(model, replace(result, t=t, T=S), 0, len(t) - 1)
        new = np.zeros_like(T)
        # Least squares leaves a radiating node at rest at 0 K where it is (D-038).
        new[0, free] = np.linalg.lstsq(np.eye(len(C)) - M, (T[-1] - T[0])[free], rcond=None)[0]
        # A second pass instead of storing the matrix of every step.
        for k in range(1, len(t)):
            C_over_h = C / (t[k] - t[k - 1])
            A = np.diag(C_over_h) - links.jacobian(S[k])[block]
            new[k, free] = np.linalg.solve(A, C_over_h * new[k - 1, free])
        largest = float(np.abs(new).max())
        if np.abs(new - d).max() <= DISTANCE_TOL * largest:
            return largest
        d = new
    return math.inf
