"""Steady-state and transient solvers.

Energy balance for diffusion node i (see docs/notes/01-thermal-networks.md):

    C_i dT_i/dt = q_i + sum_j G_ij (T_j - T_i) + sigma sum_j R_ij (T_j^4 - T_i^4)

Boundary nodes keep their prescribed temperature.

``net_heat`` evaluates the right-hand side of this balance. The solvers are
checked against closed-form solutions in ``tests/test_analytic_*.py``; their
signatures and docstrings are the contract those tests rely on.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray
from scipy.constants import Stefan_Boltzmann

from thermal_network._checks import warn
from thermal_network.loads import LoadTable
from thermal_network.model import Conductor, Model, Node, RadiativeLink

SIGMA: float = Stefan_Boltzmann
"""Stefan-Boltzmann constant [W m^-2 K^-4] (exact in the 2019 SI)."""


STEP_FACTOR: float = 2.0
"""In one Newton step a node temperature changes by at most this factor, up or
down: T_new is kept within [T / STEP_FACTOR, T * STEP_FACTOR] (D-009)."""


TRANSIENT_TOL: float = 1e-6
"""Newton stopping tolerance inside one transient time step [K] (D-011)."""

TRANSIENT_MAX_ITER: int = 30
"""Newton iterations allowed per transient time step (D-011)."""


class _Links:
    """The links of a model as index and value arrays.

    A solve evaluates the balance in every Newton iteration of every step.
    Reading the links once, instead of each time, is most of its speed.
    """

    def __init__(self, model: Model) -> None:
        self.n = model.n_nodes
        self.G, self.a, self.b = self._arrays(model, [(c.a, c.b, c.G) for c in model.conductors])
        radiative = [(r.a, r.b, SIGMA * r.R) for r in model.radiative_links]
        self.R, self.ra, self.rb = self._arrays(model, radiative)
        self.conduction = self._operator(self.G, self.a, self.b)
        self.radiation = self._operator(self.R, self.ra, self.rb)

    @staticmethod
    def _arrays(
        model: Model, links: list[tuple[str, str, float]]
    ) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.intp]]:
        return (
            np.array([value for *_, value in links], dtype=np.float64),
            np.array([model.index(a) for a, *_ in links], dtype=np.intp),
            np.array([model.index(b) for _, b, _ in links], dtype=np.intp),
        )

    def _operator(
        self, value: NDArray[np.float64], a: NDArray[np.intp], b: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        """Matrix L with L @ x = heat into every node for the fluxes value (x_a - x_b)."""
        L = np.zeros((self.n, self.n), dtype=np.float64)
        for i, j, sign in ((a, a, -1.0), (b, b, -1.0), (a, b, 1.0), (b, a, 1.0)):
            np.add.at(L, (i, j), sign * value)
        return L

    def _check(self, T: NDArray[np.float64]) -> NDArray[np.float64]:
        T = np.asarray(T, dtype=np.float64)
        if T.shape != (self.n,):
            raise ValueError(f"T must have shape ({self.n},), got {T.shape}")
        return T

    def net_heat(self, loads: NDArray[np.float64], T: NDArray[np.float64]) -> NDArray[np.float64]:
        T = self._check(T)
        Q = loads.copy()  # always 0 for boundary nodes
        # Compute the flux of a link once, from a to b. Add it at one end and
        # subtract it at the other, so that nothing is lost to rounding.
        T4 = T**4
        for value, a, b, x in (
            (self.G, self.a, self.b, T),
            (self.R, self.ra, self.rb, T4),
        ):
            flux = value * (x[a] - x[b])
            Q += np.bincount(b, flux, self.n) - np.bincount(a, flux, self.n)
        # No special case for boundaries: a boundary has no load, so its entry
        # is the heat that the network sends into it, i.e. the heat it absorbs.
        return Q

    def jacobian(self, T: NDArray[np.float64]) -> NDArray[np.float64]:
        # d(flux)/dT_k acts on column k: G for conduction, 4 sigma R T_k^3 for
        # radiation.
        T = self._check(T)
        return np.asarray(self.conduction + self.radiation * (4.0 * T**3), dtype=np.float64)


def net_heat(model: Model, T: NDArray[np.float64]) -> NDArray[np.float64]:
    """Net heat flow into every node [W] at temperatures ``T`` [K].

    For a diffusion node this is the right-hand side of the energy balance
    (C_i dT_i/dt). For a boundary node it is the heat the network delivers to
    that boundary, which the boundary absorbs.

    Args:
        model: The thermal network.
        T: Temperatures of all nodes, shape (n_nodes,), in model index order.

    Returns:
        Array of shape (n_nodes,).

    Raises:
        ValueError: If ``T`` does not have shape (n_nodes,).
    """
    return _Links(model).net_heat(model.loads(), T)


def jacobian(model: Model, T: NDArray[np.float64]) -> NDArray[np.float64]:
    """Jacobian of :func:`net_heat`: ``J[i, k] = dQ_i / dT_k`` [W/K].

    Covers all nodes, boundaries included, in model index order. A solver
    that treats boundary temperatures as fixed uses the diffusion-node block
    ``J[np.ix_(free, free)]`` with ``free = ~model.boundary_mask()``.

    ``J[i, k]`` is nonzero only if ``i == k`` or nodes i and k share a link.
    Every column sums to zero, because ``net_heat(T).sum()`` does not
    depend on ``T``.

    Args:
        model: The thermal network.
        T: Temperatures of all nodes, shape (n_nodes,), in model index order.

    Returns:
        Dense array of shape (n_nodes, n_nodes).

    Raises:
        ValueError: If ``T`` does not have shape (n_nodes,).
    """
    return _Links(model).jacobian(T)


def solve_steady(
    model: Model,
    T_guess: NDArray[np.float64] | None = None,
    tol: float = 1e-9,
    max_iter: int = 50,
) -> NDArray[np.float64]:
    """Solve net_heat(T) = 0 on all diffusion nodes.

    Newton's method on the diffusion nodes, boundary temperatures fixed. Far
    from the solution each node's step is limited on its own so that its
    temperature changes by at most a factor ``STEP_FACTOR`` up or down; this
    also keeps every temperature above 0 K. See DECISIONS.md D-008 to D-010.

    Args:
        model: The thermal network. Must contain at least one boundary node,
            otherwise the steady state is not unique.
        T_guess: Starting temperatures [K], shape (n_nodes,). Defaults to the
            model's initial temperatures. Boundary entries are ignored.
        tol: Convergence tolerance [K]. The iteration stops when the largest
            temperature change of a full (undamped) Newton step is below
            ``tol``; that step is applied before returning. Close to a simple
            root Newton converges quadratically, so the remaining error is
            then far below ``tol``. Not at a multiple root: a node that only
            radiates to a 0 K sink with no load has the root T = 0 four times
            over, and each step only multiplies T by 3/4 (more iterations
            needed; the remaining error is up to 3 ``tol``).
        max_iter: Maximum number of iterations.

    Returns:
        Temperatures of all nodes [K], shape (n_nodes,).

    Raises:
        ValueError: If the model has no boundary node, if a diffusion node has
            no path to any boundary node, or if ``T_guess`` is invalid.
        RuntimeError: If the iteration does not converge within ``max_iter``,
            if the Jacobian becomes singular, or if repeated damping reveals a power deficit
            at 0 K, or if the final step leaves
            a diffusion node below 0 K (no physical solution).

    A model of boundary nodes only returns their fixed temperatures.
    """
    boundary = model.boundary_mask()
    if not boundary.any():
        raise ValueError("model has no boundary node, so the steady state is not unique")
    _check_paths_to_boundary(model)
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"tol must be > 0 and finite, got {tol!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")

    free = ~boundary
    T_fixed = model.initial_temperatures()
    if not free.any():
        return T_fixed  # nothing to solve, as in solve_transient
    if T_guess is None:
        T = T_fixed.copy()
    else:
        T = np.array(T_guess, dtype=np.float64)  # copy: the caller's array is kept
        if T.shape != (model.n_nodes,):
            raise ValueError(f"T_guess must have shape ({model.n_nodes},), got {T.shape}")
        T[boundary] = T_fixed[boundary]
    if not (np.all(np.isfinite(T[free])) and np.all(T[free] > 0.0)):
        raise ValueError(
            "T_guess (or the model's T0 when T_guess is None) must be finite and "
            "> 0 K on every diffusion node"
        )

    free_idx = np.flatnonzero(free)
    links, q = _Links(model), model.loads()
    steps: list[float] = []  # max |dT| of each full Newton step, for diagnostics

    before_limits = None
    for iteration in range(1, max_iter + 1):
        if iteration == max_iter - 3:
            before_limits = T[free]
        F = links.net_heat(q, T)[free]
        J = links.jacobian(T)[np.ix_(free, free)]
        try:
            # float64 explicitly: older NumPy stubs type solve() as generic floating.
            dT = np.asarray(np.linalg.solve(J, -F), dtype=np.float64)
        except np.linalg.LinAlgError as err:
            raise RuntimeError(
                f"singular Jacobian at iteration {iteration}; check for nodes at or "
                "near 0 K that are linked by radiation only"
            ) from err

        step = float(np.abs(dT).max())
        if not np.isfinite(step):
            raise RuntimeError(f"non-finite Newton step at iteration {iteration}")
        steps.append(step)

        if step < tol:
            T[free] += dT
            if np.any(T[free] < 0.0):
                _resolve_cooling(model, T, free, f"iteration {iteration}")
            return T

        # Damping, per node and relative (D-009). Radiation scales with T^4, so
        # how far a tangent can be trusted depends on T itself: limit each node
        # to a factor STEP_FACTOR. Limiting nodes one by one changes the Newton
        # direction, but scaling the whole step would let one node with a huge,
        # meaningless step (a cold node, whose own slope 4 sigma R T^3 is ~0)
        # freeze all the others. The lower limit also keeps T > 0: T^4 is even,
        # so Newton could otherwise converge to a negative "solution".
        T[free] = _limit_step(T[free], dT)

    if before_limits is not None and _resolve_cooling(
        model, T, free, "steady solve", before_limits
    ):
        return T
    names = [model.nodes[i].name for i in free_idx]
    F = net_heat(model, T)[free]
    i_F = int(np.argmax(np.abs(F)))
    i_T = int(np.argmax(np.abs(dT)))
    recent = ", ".join(f"{s:.2g}" for s in steps[-5:])
    raise RuntimeError(
        f"solve_steady did not converge in {max_iter} iterations (tol = {tol:g} K):\n"
        f"  last max|dT| = {steps[-1]:.2e} K at node {names[i_T]!r} "
        f"(T = {T[free_idx[i_T]]:.1f} K)\n"
        f"  last max|F|  = {abs(F[i_F]):.2e} W at node {names[i_F]!r}\n"
        f"  step sizes, last {min(5, len(steps))} iterations: {recent} K\n"
        "Try a better T_guess or a larger max_iter."
    )


def _neighbours(model: Model, name: str) -> Iterator[tuple[Node, Conductor | RadiativeLink]]:
    links: list[Conductor | RadiativeLink] = [*model.conductors, *model.radiative_links]
    for link in links:
        if name in (link.a, link.b):
            other = link.b if name == link.a else link.a
            yield model.nodes[model.index(other)], link


def _resolve_cooling(
    model: Model,
    T: NDArray[np.float64],
    free: NDArray[np.bool_],
    where: str,
    before: NDArray[np.float64] | None = None,
    transient: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> bool:
    """Check a negative final step or four successive lower limits (D-029).

    Test zero directly. Only accept it if the full free-node balance is
    exactly zero. A deficit with moving neighbours is a diagnostic only.
    """
    candidates = T[free] < 0.0 if before is None else T[free] <= before / STEP_FACTOR**4
    if not candidates.any():
        return False
    indices = np.flatnonzero(free)[candidates]
    trial = T.copy()
    trial[indices] = 0.0
    balance = net_heat(model, trial)[free]
    if transient is not None:
        C_over_h, T_prev, q_table = transient
        balance -= C_over_h * (trial[free] - T_prev)
        balance += q_table
    if np.all(balance == 0.0):
        T[indices] = 0.0
        return True

    for i, power in zip(indices, balance[candidates], strict=True):
        name = model.nodes[i].name
        if before is None:
            raise RuntimeError(
                f"node {name!r} would be at {T[i]:.3g} K, below 0 K, after {where}: "
                "no physical solution for this step (check its loads)"
            )
        if power < 0.0:
            coupled = any(not other.boundary for other, _ in _neighbours(model, name))
            diagnosis = "may have no physical solution" if coupled else "has no physical solution"
            raise RuntimeError(
                f"{where}: node {name!r} repeatedly limited towards 0 K. It "
                f"{diagnosis} ({power:.4g} W in the zero-temperature trial), "
                "check its loads and links"
            )
    return False


def _limit_step(T: NDArray[np.float64], dT: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply a Newton step, keeping each temperature within a factor STEP_FACTOR.

    Returns ``T + dT`` clipped to ``[T / STEP_FACTOR, T * STEP_FACTOR]`` node by
    node (D-009). A node at exactly 0 K (possible as a transient initial
    state) has no upper limit, since ``STEP_FACTOR * 0`` would pin it there; the
    lower limit 0 still keeps it from going negative.
    """
    upper = np.where(T > 0.0, T * STEP_FACTOR, np.inf)
    return np.clip(T + dT, T / STEP_FACTOR, upper)


def _check_paths_to_boundary(model: Model) -> None:
    """Raise ValueError if some diffusion node has no path to a boundary node.

    Such a sub-network has no unique steady state (singular Jacobian block).
    Breadth-first search over all links, starting from every boundary node.
    """
    neighbours: list[list[int]] = [[] for _ in range(model.n_nodes)]
    pairs = [(c.a, c.b) for c in model.conductors] + [(r.a, r.b) for r in model.radiative_links]
    for a, b in pairs:
        ia, ib = model.index(a), model.index(b)
        neighbours[ia].append(ib)
        neighbours[ib].append(ia)

    reached = model.boundary_mask()
    queue = [int(i) for i in np.flatnonzero(reached)]
    while queue:
        i = queue.pop()
        for j in neighbours[i]:
            if not reached[j]:
                reached[j] = True
                queue.append(j)

    if not reached.all():
        isolated = ", ".join(repr(model.nodes[i].name) for i in np.flatnonzero(~reached))
        raise ValueError(
            f"nodes {isolated} have no conductive or radiative path to any boundary "
            "node, so their steady state is not unique"
        )


def _check_cooling_horizon(model: Model, loads: LoadTable | None, t_end: float) -> None:
    """Catch impossible cooling even when a large implicit step stays positive.

    For a node with only fixed neighbours, use peak table power and drop
    outgoing radiation. This gives an upper bound C dT/dt <= P - G T,
    exact for constant power with conduction alone (D-029).
    """
    peak = {} if loads is None else dict(zip(loads.names, loads.values.max(axis=1), strict=True))
    for node in model.nodes:
        q = node.q + float(peak.get(node.name, 0.0))
        if node.boundary or q >= 0.0:
            continue
        inputs = [q]
        conductance = 0.0
        for other, link in _neighbours(model, node.name):
            if not other.boundary:
                break
            if isinstance(link, Conductor):
                conductance += link.G
                inputs.append(link.G * other.T0)
            else:
                inputs.append(SIGMA * link.R * other.T0**4)
        else:
            deficit = -math.fsum(inputs)
            if deficit <= 0.0:
                continue
            if conductance == 0.0:
                limit = node.capacitance * node.T0 / deficit
            else:
                limit = node.capacitance / conductance * math.log1p(conductance * node.T0 / deficit)
            if t_end > limit and not math.isclose(t_end, limit, rel_tol=1e-12):
                raise RuntimeError(
                    f"node {node.name!r} would fall below 0 K for a run beyond "
                    f"{limit:.8g} s: no physical solution through {t_end:g} s "
                    "(check its loads and links)"
                )


def _check_emission(model: Model, loads: LoadTable | None, stacklevel: int) -> None:
    """Warn if a node takes orbital loads but cannot radiate to any boundary (D-048)."""
    if loads is None or not loads._emitting:
        return
    boundaries = {node.name for node in model.nodes if node.boundary}
    linked = {link.a for link in model.radiative_links if link.b in boundaries}
    linked |= {link.b for link in model.radiative_links if link.a in boundaries}
    if missing := sorted(loads._emitting - linked):
        warn(
            f"{', '.join(map(repr, missing))} absorb orbital loads but have no radiative link "
            "to a boundary node. Call add_to(model) on every surface",
            stacklevel + 1,
        )


def solve_transient(
    model: Model,
    t_end: float,
    dt: float,
    loads: LoadTable | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Integrate the energy balance from t = 0 to ``t_end`` with fixed step ``dt``.

    Backward (implicit) Euler, first-order accurate. Each step solves, for the
    diffusion nodes,

        R(T) = C / dt * (T - T_prev) - net_heat(T) - q_table = 0

    with Newton's method (matrix C / dt - J), starting from the previous step
    and limiting each iterate with the same per-node rule as ``solve_steady``.
    Newton stops when its step is below ``TRANSIENT_TOL``; that step is applied.
    Boundary nodes keep their temperature. Unlike the steady problem, no
    boundary node is required: C / dt makes every step well posed.

    ``q_table`` is the exact average of the time-dependent loads over the step
    (D-013), added to the constant loads of the model. It does not depend on T,
    so the Newton matrix is unchanged.

    Args:
        model: The thermal network. Initial state is model.initial_temperatures().
        t_end: End time [s], > 0; must be an integer multiple of ``dt`` (to a
            relative tolerance of 1e-9).
        dt: Time step [s], > 0.
        loads: Optional time-dependent loads, added to the model's constant
            loads. Must cover [0, t_end] and name only diffusion nodes. A table
            that ends before ``t_end`` by a relative 1e-12 or less (rounding of
            ``n * dt``) ends the run at the table's last time.

    Returns:
        ``(t, T)`` with ``t`` of shape (n_steps + 1,) starting at 0 and ending at
        ``t_end`` (or at the end of the table, see ``loads``), and ``T`` of shape
        (n_steps + 1, n_nodes) in kelvin.

    Raises:
        ValueError: If ``dt`` or ``t_end`` is not finite and positive,
            ``t_end`` is not an integer multiple of ``dt``, or ``loads`` names
            an unknown or boundary node or does not cover [0, t_end].
        RuntimeError: If Newton does not converge within ``TRANSIENT_MAX_ITER``
            iterations in some time step, if a fixed-neighbour cooling bound
            rules out the requested run, or if a step leaves a diffusion node
            below 0 K (no physical solution, e.g. a node at 0 K losing heat).
    """
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt!r}")
    if not (math.isfinite(t_end) and t_end > 0.0):
        raise ValueError(f"t_end must be finite and > 0, got {t_end!r}")
    # 0.3 / 0.1 is 2.9999999999999996 in floating point: round, then check.
    n_steps = round(t_end / dt)
    if n_steps < 1 or not math.isclose(n_steps * dt, t_end, rel_tol=1e-9):
        raise ValueError(f"t_end = {t_end!r} s is not an integer multiple of dt = {dt!r} s")

    _check_emission(model, loads, 2)
    # n * (P / n) can exceed P by one rounding error. A table over [0, P] then
    # ends just before t_end: end the run with the table (D-011).
    if (
        loads is not None
        and loads.t_end < t_end
        and math.isclose(loads.t_end, t_end, rel_tol=1e-12)
    ):
        t_end = loads.t_end
    # The time grid is built from t_end, so t[-1] == t_end exactly; the step
    # actually taken differs from dt by at most the 1e-9 checked above.
    t = np.linspace(0.0, t_end, n_steps + 1)
    return t, _integrate_uniform(model, t, loads)


def _integrate_uniform(
    model: Model, t: NDArray[np.float64], loads: LoadTable | None
) -> NDArray[np.float64]:
    """One uniform interval, using cycle-local times for external loads (D-037)."""
    n_steps = len(t) - 1
    t_end = float(t[-1])
    duration = t_end - float(t[0])
    h = duration / n_steps
    free = ~model.boundary_mask()
    load_rows = _load_rows(model, free, loads, t_end)
    T = model.initial_temperatures()
    _check_cooling_horizon(model, loads, duration)
    history = np.empty((n_steps + 1, model.n_nodes), dtype=np.float64)
    history[0] = T
    if not free.any():
        history[1:] = T
        return history

    links, q = _Links(model), model.loads()
    block = np.ix_(free, free)
    C_over_h = model.capacitances()[free] / h
    names = [model.nodes[i].name for i in np.flatnonzero(free)]

    q_table = np.zeros(int(free.sum()), dtype=np.float64)

    for k in range(1, n_steps + 1):
        T_prev = T[free].copy()
        if loads is not None:
            q_table[load_rows] = loads.mean(t[k - 1], t[k])
        before_limits = None
        for iteration in range(TRANSIENT_MAX_ITER):
            if iteration == TRANSIENT_MAX_ITER - 4:
                before_limits = T[free]
            R = C_over_h * (T[free] - T_prev) - links.net_heat(q, T)[free] - q_table
            # C / h - J is strictly column diagonally dominant (the columns of
            # J sum to zero), so it is never singular.
            A = np.diag(C_over_h) - links.jacobian(T)[block]
            dT = np.asarray(np.linalg.solve(A, -R), dtype=np.float64)
            step = float(np.abs(dT).max())
            if step < TRANSIENT_TOL:
                T[free] += dT
                if np.any(T[free] < 0.0):
                    _resolve_cooling(
                        model,
                        T,
                        free,
                        f"time step {k} (t = {t[k]:g} s)",
                        transient=(C_over_h, T_prev, q_table),
                    )
                break
            if not np.isfinite(step):
                raise RuntimeError(f"non-finite Newton step in time step {k} (t = {t[k]:g} s)")
            T[free] = _limit_step(T[free], dT)
        else:
            if before_limits is not None and _resolve_cooling(
                model,
                T,
                free,
                f"time step {k} (t = {t[k]:g} s)",
                before_limits,
                (C_over_h, T_prev, q_table),
            ):
                history[k] = T
                continue
            i = int(np.argmax(np.abs(dT)))
            raise RuntimeError(
                f"Newton did not converge in time step {k} of {n_steps} "
                f"(t = {t[k]:g} s) within {TRANSIENT_MAX_ITER} iterations:\n"
                f"  last max|dT| = {step:.2e} K at node {names[i]!r} (T = {T[free][i]:.1f} K)\n"
                f"  last max|R|  = {np.abs(R).max():.2e} W\n"
                "Try a smaller dt: it makes each step closer to the previous state."
            )
        history[k] = T

    return history


def _load_rows(
    model: Model, free: NDArray[np.bool_], loads: LoadTable | None, t_end: float
) -> NDArray[np.intp]:
    """Positions, among the diffusion nodes, of the nodes named in ``loads``."""
    if loads is None:
        return np.zeros(0, dtype=np.intp)
    position = np.cumsum(free) - 1  # node index -> position among diffusion nodes
    rows = []
    for name in loads.names:
        try:
            i = model.index(name)
        except KeyError:
            raise ValueError(f"load table names unknown node {name!r}") from None
        if not free[i]:
            raise ValueError(f"load table names boundary node {name!r}; its temperature is fixed")
        rows.append(int(position[i]))
    if loads.t_start > 0.0 or loads.t_end < t_end:
        raise ValueError(
            f"load table covers [{loads.t_start:g}, {loads.t_end:g}] s, "
            f"but the run needs [0, {t_end:g}] s"
        )
    return np.array(rows, dtype=np.intp)
