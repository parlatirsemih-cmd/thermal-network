"""Steady-state and transient solvers.

Energy balance for diffusion node i (see docs/notes/01-thermal-networks.md):

    C_i dT_i/dt = q_i + sum_j G_ij (T_j - T_i) + sigma sum_j R_ij (T_j^4 - T_i^4)

Boundary nodes keep their prescribed temperature.

``net_heat`` evaluates the right-hand side of this balance. The solvers are
checked against closed-form solutions in ``tests/test_analytic_*.py``; their
signatures and docstrings are the contract those tests rely on.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.constants import Stefan_Boltzmann

from thermal_network.model import Model

SIGMA: float = Stefan_Boltzmann
"""Stefan-Boltzmann constant [W m^-2 K^-4] (exact in the 2019 SI)."""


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
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (model.n_nodes,):
        raise ValueError(f"T must have shape ({model.n_nodes},), got {T.shape}")

    # Start from the internal loads (always 0 for boundary nodes);
    # model.loads() returns a new array.
    Q = model.loads()

    # Each link: compute the flux once, add it at one end, subtract it at the
    # other. flux_ab is the heat flowing from a to b, i.e. into b.
    for c in model.conductors:
        ia, ib = model.index(c.a), model.index(c.b)
        flux_ab = c.G * (T[ia] - T[ib])
        Q[ia] -= flux_ab
        Q[ib] += flux_ab

    for r in model.radiative_links:
        ia, ib = model.index(r.a), model.index(r.b)
        flux_ab = SIGMA * r.R * (T[ia] ** 4 - T[ib] ** 4)
        Q[ia] -= flux_ab
        Q[ib] += flux_ab

    # No special case for boundaries: a boundary has no load, so its entry is
    # exactly the sum of the fluxes the network sends into it, i.e. the heat it
    # absorbs.
    return Q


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
    T = np.asarray(T, dtype=np.float64)
    n = model.n_nodes
    if T.shape != (n,):
        raise ValueError(f"T must have shape ({n},), got {T.shape}")

    J = np.zeros((n, n), dtype=np.float64)

    # Same pattern as net_heat. A link carries flux_ab(T_a, T_b) out of a and
    # into b, so it adds four entries: -/+ d(flux_ab)/dT_a in column a, and
    # -/+ d(flux_ab)/dT_b in column b.
    def add_link(ia: int, ib: int, dflux_dTa: float, dflux_dTb: float) -> None:
        J[ia, ia] -= dflux_dTa
        J[ib, ia] += dflux_dTa
        J[ia, ib] -= dflux_dTb
        J[ib, ib] += dflux_dTb

    for c in model.conductors:
        # flux_ab = G (T_a - T_b)
        add_link(model.index(c.a), model.index(c.b), c.G, -c.G)

    for r in model.radiative_links:
        # flux_ab = sigma R (T_a^4 - T_b^4)
        ia, ib = model.index(r.a), model.index(r.b)
        k = 4.0 * SIGMA * r.R
        add_link(ia, ib, k * T[ia] ** 3, -k * T[ib] ** 3)

    return J


def solve_steady(
    model: Model,
    T_guess: NDArray[np.float64] | None = None,
    tol: float = 1e-9,
    max_iter: int = 50,
) -> NDArray[np.float64]:
    """Solve net_heat(T) = 0 on all diffusion nodes.

    Args:
        model: The thermal network. Must contain at least one boundary node,
            otherwise the steady state is not unique.
        T_guess: Starting temperatures [K], shape (n_nodes,). Defaults to the
            model's initial temperatures. Boundary entries are ignored.
        tol: Convergence tolerance (definition is part of the implementation;
            document it here).
        max_iter: Maximum number of iterations.

    Returns:
        Temperatures of all nodes [K], shape (n_nodes,).

    Raises:
        ValueError: If the model has no boundary node.
        RuntimeError: If the iteration does not converge within ``max_iter``.
    """
    raise NotImplementedError("solver core: to be written")


def solve_transient(
    model: Model,
    t_end: float,
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Integrate the energy balance from t = 0 to ``t_end`` with fixed step ``dt``.

    Phase 0 target: backward (implicit) Euler, first-order accurate.

    Args:
        model: The thermal network. Initial state is model.initial_temperatures().
        t_end: End time [s]; must be an integer multiple of ``dt``.
        dt: Time step [s].

    Returns:
        ``(t, T)`` with ``t`` of shape (n_steps + 1,) starting at 0 and ending at
        ``t_end``, and ``T`` of shape (n_steps + 1, n_nodes) in kelvin.
    """
    raise NotImplementedError("solver core: to be written")
