"""The repeating state of a cycle, found by Newton's method (D-049)."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import replace

from thermal_network.heat_flows import periodic_error
from thermal_network.loads import LoadTable
from thermal_network.mission import MissionCase, MissionResult, solve_mission
from thermal_network.model import Model
from thermal_network.solvers import solve_steady

MAX_CYCLES = 20


def solve_periodic(
    model: Model,
    case: MissionCase,
    dt: float,
    loads: LoadTable | None = None,
    *,
    tol: float = 1e-4,
) -> MissionResult:
    """One cycle that starts and ends in the same state, within tol [K] at every node.

    Repeating a cycle until it stops changing takes many cycles if a node is
    slow, and stops too early: the change per cycle is smaller than the distance
    that is left. Here every cycle gives an estimate of that distance
    (``periodic_error``), which corrects the start of the next one. This is
    Newton's method for T(end) - T(start) = 0, so three or four cycles are enough.

    The first guess is the steady state for the averages over the cycle. The T0 of
    the model only starts that solution. case.repeats is ignored. Thermostats
    are not supported, since their switching may never repeat: start
    ``solve_mission`` from this result and average over cycles instead.

    Raises:
        ValueError: If a node has no path to a boundary, a node changes too
            slowly to be resolved, or the state would lie below 0 K.
        RuntimeError: If 20 cycles do not reach tol.
    """
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")
    case = replace(case, repeats=1)
    start = _mean_state(model, case, loads)
    for _ in range(MAX_CYCLES):
        run = solve_mission(start, case, dt, loads)
        error = periodic_error(start, run)
        if not error:  # boundary nodes only
            return run
        worst = max(error, key=lambda name: abs(error[name]))
        if abs(error[worst]) < tol:
            return run
        start = _with_temperatures(
            model, {n.name: n.T0 + error[n.name] for n in start.nodes if not n.boundary}
        )
    raise RuntimeError(
        f"no periodic state after {MAX_CYCLES} cycles: node {worst!r} is still about "
        f"{abs(error[worst]):.3g} K away"
    )


def _with_temperatures(model: Model, T: dict[str, float]) -> Model:
    out = copy(model)
    out.nodes = [replace(n, T0=T[n.name]) if n.name in T else n for n in model.nodes]
    return out


def _mean_state(model: Model, case: MissionCase, loads: LoadTable | None) -> Model:
    """The model at the steady state for loads and boundaries averaged over the cycle."""
    starts = [mode.start_s for mode in case.modes]
    shares = [
        (end - begin) / case.period_s
        for begin, end in zip(starts, [*starts[1:], case.period_s], strict=True)
    ]
    table = {}
    if loads is not None:
        table = dict(zip(loads.names, loads.mean(0.0, case.period_s), strict=True))
    mean = copy(model)
    mean.nodes = []
    for node in model.nodes:
        pairs = list(zip(shares, case.modes, strict=True))
        if node.boundary:
            T = sum(share * mode.boundary_k.get(node.name, node.T0) for share, mode in pairs)
            mean.nodes.append(replace(node, T0=T))
        else:
            q = sum(share * mode.heat_w.get(node.name, node.q) for share, mode in pairs)
            mean.nodes.append(replace(node, q=q + float(table.get(node.name, 0.0))))
    T_mean = solve_steady(mean)
    return _with_temperatures(
        model,
        {n.name: float(T_mean[i]) for i, n in enumerate(model.nodes) if not n.boundary},
    )
