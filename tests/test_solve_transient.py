"""Behaviour of solve_transient beyond the analytic cases: contract and edge cases (D-011)."""

import numpy as np
import pytest
from models import make_mixed_model

import thermal_network.solvers as solvers
from thermal_network import Model, solve_transient


def test_float_multiple_accepted_and_end_time_exact() -> None:
    """1.0 / 0.1 is not exactly 10 in floating point; it must still be accepted."""
    t, T = solve_transient(make_mixed_model(), t_end=1.0, dt=0.1)
    assert t.size == 11
    assert t[0] == 0.0 and t[-1] == 1.0
    assert T.shape == (11, 3)


@pytest.mark.parametrize(
    ("t_end", "dt"),
    [(1.05, 0.1), (1.0, 0.0), (1.0, -0.1), (0.0, 0.1), (-1.0, 0.1), (np.inf, 1.0), (1.0, np.nan)],
)
def test_bad_time_arguments_rejected(t_end: float, dt: float) -> None:
    with pytest.raises(ValueError):
        solve_transient(make_mixed_model(), t_end=t_end, dt=dt)


def test_closed_system_conserves_energy() -> None:
    """No boundary node: allowed in a transient. Backward Euler conserves the
    total stored energy exactly: sum C_i T_i grows by sum q * t."""
    m = Model()
    m.add_node("a", capacitance=100.0, T0=300.0, q=5.0)
    m.add_node("b", capacitance=300.0, T0=250.0)
    m.add_conductor("a", "b", G=0.5)
    m.add_radiative_link("a", "b", R=0.02)
    C = m.capacitances()

    t, T = solve_transient(m, t_end=1000.0, dt=10.0)

    np.testing.assert_allclose(T @ C, C @ T[0] + 5.0 * t, rtol=1e-12)


def test_node_starting_at_zero_kelvin_heats_up() -> None:
    """A relative step limit would pin a node at 0 K (2 * 0 = 0); it must not."""
    m = Model()
    m.add_node("n", capacitance=50.0, T0=0.0, q=10.0)
    m.add_boundary("space", T=0.0)
    m.add_radiative_link("n", "space", R=0.01)

    _, T = solve_transient(m, t_end=10.0, dt=1.0)

    # Radiation at these temperatures is negligible: T ~ q t / C.
    np.testing.assert_allclose(T[:, 0], 10.0 * np.arange(11) / 50.0, rtol=1e-4)


def test_boundary_only_model_is_constant() -> None:
    m = Model()
    m.add_boundary("a", T=300.0)
    m.add_boundary("b", T=3.0)
    t, T = solve_transient(m, t_end=10.0, dt=5.0)
    np.testing.assert_array_equal(T, [[300.0, 3.0]] * 3)


def test_non_convergence_reports_step_and_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solvers, "TRANSIENT_MAX_ITER", 1)
    m = make_mixed_model(capacitance=50.0)
    with pytest.raises(RuntimeError, match=r"time step 1 of 3 \(t = 10 s\)") as info:
        solve_transient(m, t_end=30.0, dt=10.0)
    assert "smaller dt" in str(info.value)
