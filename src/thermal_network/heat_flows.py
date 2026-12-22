"""Heat accounting and distance from the periodic state of a mission run (D-038)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from thermal_network.loads import LoadTable
from thermal_network.mission import MissionResult, MissionSpan
from thermal_network.model import Model
from thermal_network.solvers import SIGMA, _check_paths_to_boundary, jacobian

BALANCE_TOL: float = 1e-6
"""Largest accepted node imbalance, relative to heat handled by that node (D-038)."""


@dataclass(frozen=True)
class NodeHeat:
    """Heat into one diffusion node over a cycle [J]. Positive values warm the node."""

    internal_j: float
    external_j: float
    conduction_j: float
    radiation_j: float
    stored_j: float

    @property
    def residual_j(self) -> float:
        """Inputs minus storage. Zero up to rounding and the Newton tolerance."""
        inputs = (self.internal_j, self.external_j, self.conduction_j, self.radiation_j)
        return math.fsum((*inputs, -self.stored_j))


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
    including reflections, not only the direct view.
    """

    duration_s: float
    nodes: Mapping[str, NodeHeat]
    boundary_j: Mapping[str, float]
    links: tuple[LinkHeat, ...]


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
            values = (internal[i], external[i], conduction[i], radiation[i], stored)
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
    )


def periodic_error(model: Model, result: MissionResult) -> dict[str, float]:
    """Estimated distance of the last cycle from the periodic state [K], per node.

    Returns T_periodic - T at the start of the last cycle for every diffusion
    node. The change over a cycle is not this distance: a slow node that
    keeps the fraction r of an error per cycle changes by only (1 - r) of it.
    The estimate solves (I - M) e = T_end - T_start with M the product of the
    linearised time steps, exact for a network without radiation and first
    order in e otherwise. For conduction alone, reject negative temperatures
    at the sampled times of the periodic solution. For nonlinear models this
    estimate alone cannot establish existence or physical feasibility.

    Raises:
        ValueError: If the nodes do not match the run or a diffusion node has
            no path to a boundary, the linearised estimate is singular, or
            the conductive periodic solution drops below zero kelvin.
    """
    spans = _cycle(model, result, -1)
    _check_paths_to_boundary(model)
    free = ~model.boundary_mask()
    names = [n.name for n in model.nodes if not n.boundary]
    if not names:
        return {}
    block = np.ix_(free, free)
    C = model.capacitances()[free]
    M = np.eye(len(names))
    first, last = spans[0].first, spans[-1].last
    for k in range(first + 1, last + 1):
        C_over_h = C / (result.t[k] - result.t[k - 1])
        A = np.diag(C_over_h) - jacobian(model, result.T[k])[block]
        M = np.linalg.solve(A, C_over_h[:, None] * M)
    change = (result.T[last] - result.T[first])[free]
    system = np.eye(len(names)) - M
    # A pure radiative node resting at 0 K has zero differential conductance.
    # Its cycle already repeats. Only pin it when its linearised row and
    # column are uncoupled, so no change elsewhere is silently discarded.
    zero = np.all(result.T[first : last + 1, free] == 0.0, axis=0)
    isolated = np.all(system == 0.0, axis=0) & np.all(system == 0.0, axis=1)
    pinned = zero & isolated
    system[pinned, pinned] = 1.0
    try:
        error = np.linalg.solve(system, change)
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular periodic estimate: check time scales and coupling") from exc

    if not model.radiative_links and np.any(error < 0):
        # The linear difference evolves homogeneously under identical forcing.
        # Check intermediate samples too, since heating can follow cooling.
        J = jacobian(model, result.T[first])[block]
        correction = error
        for k in range(first, last + 1):
            if k > first:
                C_over_h = C / (result.t[k] - result.t[k - 1])
                correction = np.linalg.solve(np.diag(C_over_h) - J, C_over_h * correction)
            predicted = result.T[k, free] + correction
            if np.any(predicted < -1e-8):
                idx = int(np.argmin(predicted))
                raise ValueError(
                    f"periodic solution below 0 K at node {names[idx]!r}, "
                    f"t={result.t[k] - result.t[first]:.8g} s: {predicted[idx]:.8g} K"
                )
    return dict(zip(names, map(float, error), strict=True))
