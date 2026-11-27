"""Analytic validation cases for the transient solver (VALIDATION.md V-04..V-07).

Tolerances assume backward Euler. Its global error for a single exponential
mode peaks near t = tau at about (dt / tau) / (2e) * |T0 - T_inf|, so with
dt / tau = 1e-3 and a 100 K swing the expected error is ~0.02 K.
"""

import numpy as np
import pytest
from analytic_solutions import (
    linear_network_transient,
    radiative_equilibrium,
    single_node_conductive_cooling,
    single_node_radiative_cooling,
)

from thermal_network import Model, solve_transient

# Remove this marker once solve_transient is implemented.
pytestmark = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="solver core not implemented yet"
)

ATOL_K = 0.05


def conductive_cooling_model() -> Model:
    m = Model()
    m.add_node("n", capacitance=1000.0, T0=373.15)  # tau = C / G = 1000 s
    m.add_boundary("b", T=273.15)
    m.add_conductor("n", "b", G=1.0)
    return m


def test_v04_single_node_conductive_cooling() -> None:
    m = conductive_cooling_model()
    t, T = solve_transient(m, t_end=5000.0, dt=1.0)

    assert t[0] == 0.0 and t[-1] == pytest.approx(5000.0)
    assert T.shape == (t.size, 2)
    np.testing.assert_allclose(T[0], m.initial_temperatures())
    np.testing.assert_allclose(T[:, 1], 273.15)  # boundary must not move
    expected = single_node_conductive_cooling(t, 373.15, 273.15, C=1000.0, G=1.0)
    np.testing.assert_allclose(T[:, 0], expected, rtol=0, atol=ATOL_K)


def test_v04_observed_order_of_accuracy() -> None:
    """Halving dt should halve the error for a first-order method."""
    m = conductive_cooling_model()
    errors = []
    for dt in (20.0, 10.0, 5.0):
        t, T = solve_transient(m, t_end=2000.0, dt=dt)
        ref = single_node_conductive_cooling(t, 373.15, 273.15, C=1000.0, G=1.0)
        errors.append(np.abs(T[:, 0] - ref).max())
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(orders, 1.0, atol=0.1)


def test_v05_three_node_linear_transient() -> None:
    """Two diffusion nodes + boundary. Time constants ~1.7e3 s and ~1.8e2 s."""
    C1, C2, G12, G2b, q1, T_b = 500.0, 1500.0, 2.0, 1.0, 20.0, 293.15
    m = Model()
    m.add_node("n1", capacitance=C1, T0=T_b, q=q1)
    m.add_node("n2", capacitance=C2, T0=T_b)
    m.add_boundary("b", T=T_b)
    m.add_conductor("n1", "n2", G12)
    m.add_conductor("n2", "b", G2b)

    t, T = solve_transient(m, t_end=10_000.0, dt=1.0)

    K = np.array([[G12, -G12], [-G12, G12 + G2b]])
    b = np.array([q1, G2b * T_b])
    expected = linear_network_transient(t, np.array([C1, C2]), K, b, np.array([T_b, T_b]))
    np.testing.assert_allclose(T[:, :2], expected, rtol=0, atol=ATOL_K)


def test_v06_single_node_radiative_cooling() -> None:
    C, R, T0 = 1000.0, 0.01, 400.0  # linearised tau ~ 6.9e3 s at T0
    m = Model()
    m.add_node("n", capacitance=C, T0=T0)
    m.add_boundary("space", T=0.0)
    m.add_radiative_link("n", "space", R)

    t, T = solve_transient(m, t_end=20_000.0, dt=1.0)

    expected = single_node_radiative_cooling(t, T0, C, R)
    np.testing.assert_allclose(T[:, 0], expected, rtol=0, atol=ATOL_K)


def test_v07_transient_reaches_steady_state() -> None:
    """Long transient must converge to the steady solution (consistency check)."""
    m = Model()
    m.add_node("heater", capacitance=50.0, T0=293.15, q=10.0)
    m.add_node("radiator", capacitance=50.0, T0=293.15)
    m.add_boundary("space", T=3.0)
    m.add_conductor("heater", "radiator", G=1.0)
    m.add_radiative_link("radiator", "space", R=0.01)

    # Slowest linearised mode: (C1 + C2) / (4 sigma R T_rad^3) ~ 0.9e3 s; run ~20 of them.
    _, T = solve_transient(m, t_end=20_000.0, dt=10.0)

    T_rad = radiative_equilibrium(10.0, 0.01, 3.0)
    np.testing.assert_allclose(T[-1, :2], [T_rad + 10.0, T_rad], rtol=0, atol=1e-3)
