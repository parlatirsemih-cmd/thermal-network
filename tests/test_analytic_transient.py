"""Analytic validation cases for the transient solver (VALIDATION.md V-04..V-08, V-18b).

The cases (models, run parameters, expected solutions) are defined in
models.py, shared with scripts/update_validation.py. Tolerances assume
backward Euler. Its global error for a single exponential mode peaks near
t = tau at about (dt / tau) / (2e) * |T0 - T_inf|, so with dt / tau = 1e-3 and
a 100 K swing the expected error is ~0.02 K.
"""

import numpy as np
import pytest
from models import (
    V04_DT,
    V04_T0,
    V04_T_B,
    V04_T_END,
    V04B_DTS,
    V04B_T_END,
    V05_DT,
    V05_T_END,
    V06_DT,
    V06_T_END,
    V07_DT,
    V07_T_END,
    V08_DT,
    V08_T_END,
    V18_P_TOL,
    V18B_NS,
    backward_euler_v08,
    expected_mixed,
    expected_v04,
    expected_v05,
    expected_v06,
    expected_v08,
    make_v04_model,
    make_v05_model,
    make_v06_model,
    make_v07_model,
    make_v08_loads,
    make_v08_model,
    observed_orders,
    v08_error_bound,
    v18b_error,
    v18b_node_errors,
)

from thermal_network import solve_transient

ATOL_K = 0.05


def test_v04_single_node_conductive_cooling() -> None:
    m = make_v04_model()
    t, T = solve_transient(m, t_end=V04_T_END, dt=V04_DT)

    assert t[0] == 0.0 and t[-1] == pytest.approx(V04_T_END)
    assert T.shape == (t.size, 2)
    np.testing.assert_allclose(T[0], [V04_T0, V04_T_B])
    np.testing.assert_allclose(T[:, 1], V04_T_B)  # boundary must not move
    np.testing.assert_allclose(T[:, 0], expected_v04(t), rtol=0, atol=ATOL_K)


def test_v04_observed_order_of_accuracy() -> None:
    """Halving dt should halve the error for a first-order method."""
    m = make_v04_model()
    errors = []
    for dt in V04B_DTS:
        t, T = solve_transient(m, t_end=V04B_T_END, dt=dt)
        errors.append(np.abs(T[:, 0] - expected_v04(t)).max())
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(orders, 1.0, atol=0.1)


def test_v05_three_node_linear_transient() -> None:
    """Two diffusion nodes + boundary. Time constants ~2.1e3 s and ~1.8e2 s."""
    t, T = solve_transient(make_v05_model(), t_end=V05_T_END, dt=V05_DT)
    np.testing.assert_allclose(T[:, :2], expected_v05(t), rtol=0, atol=ATOL_K)


def test_v06_single_node_radiative_cooling() -> None:
    t, T = solve_transient(make_v06_model(), t_end=V06_T_END, dt=V06_DT)
    np.testing.assert_allclose(T[:, 0], expected_v06(t), rtol=0, atol=ATOL_K)


def test_v07_transient_reaches_steady_state() -> None:
    """Long transient must converge to the steady solution (consistency check)."""
    _, T = solve_transient(make_v07_model(), t_end=V07_T_END, dt=V07_DT)
    np.testing.assert_allclose(T[-1], expected_mixed(), rtol=0, atol=1e-3)


def test_v08_sinusoidal_load() -> None:
    """Time-dependent load: within the transfer-function bound of the exact
    solution, and equal to the discrete backward Euler prediction."""
    t, T = solve_transient(make_v08_model(), t_end=V08_T_END, dt=V08_DT, loads=make_v08_loads())

    error = np.abs(T[:, 0] - expected_v08(t)).max()
    assert error <= v08_error_bound()

    # Tight check: the discrete prediction uses the step-average load rule.
    # Evaluating the load at t_n+1 instead would shift the phase by w h / 2
    # and move the result by ~0.04 K, far above this tolerance.
    np.testing.assert_allclose(T[:, 0], backward_euler_v08(t), rtol=0, atol=1e-6)


def test_v18b_slab_nodal_order() -> None:
    """Halving the cell size should quarter the largest nodal error at
    Fo = 0.2 (p = 2). dt is small enough that the time error is about 1 % of
    the spatial error at N = 16 (VALIDATION.md, V-18 notes)."""
    orders = observed_orders([v18b_error(n) for n in V18B_NS])
    np.testing.assert_allclose(orders, 2.0, atol=V18_P_TOL)


def test_v18b_worst_node_is_not_next_to_the_wall() -> None:
    """Unlike the fin (V-18a), the slab's worst node is inside, and the node
    next to the fixed-temperature wall has the smallest error."""
    e = v18b_node_errors(8)
    assert 0 < int(np.argmax(e)) < 7
    assert int(np.argmin(e)) == 7 and e[-1] < 0.25 * e.max()
