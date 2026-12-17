"""Analytic validation cases for the steady-state solver (VALIDATION.md V-01..V-03, V-18a).

The cases themselves (models and expected solutions) are defined in models.py,
shared with scripts/update_validation.py.
"""

import numpy as np
import pytest
from models import (
    T_SPACE,
    V18_P_TOL,
    V18A_NS,
    expected_mixed,
    expected_v01,
    expected_v02,
    make_mixed_model,
    make_v01_model,
    make_v02_model,
    observed_orders,
    v18a_errors,
)

from thermal_network import Model, net_heat, solve_steady


def test_v01_linear_chain() -> None:
    """Series resistances, exact."""
    T = solve_steady(make_v01_model())
    np.testing.assert_allclose(T, expected_v01(), rtol=0, atol=1e-6)


def test_v02_radiative_equilibrium() -> None:
    T = solve_steady(make_v02_model())
    np.testing.assert_allclose(T, expected_v02(), rtol=0, atol=1e-6)
    assert T[1] == T_SPACE


def test_v03_mixed_conduction_radiation() -> None:
    T = solve_steady(make_mixed_model())
    np.testing.assert_allclose(T, expected_mixed(), rtol=0, atol=1e-6)


@pytest.mark.parametrize("T_guess", [50.0, 1000.0])
def test_v03_converges_from_poor_guess(T_guess: float) -> None:
    m = make_mixed_model()
    guess = np.full(m.n_nodes, T_guess)
    T = solve_steady(m, T_guess=guess)
    np.testing.assert_allclose(T, expected_mixed(), rtol=0, atol=1e-6)


def test_energy_conservation_at_steady_state() -> None:
    """Heat absorbed by the boundaries equals the total internal load."""
    m = make_mixed_model()
    T = solve_steady(m)
    Q = net_heat(m, T)
    boundary = m.boundary_mask()
    assert np.abs(Q[~boundary]).max() < 1e-8
    assert Q[boundary].sum() == pytest.approx(m.loads().sum(), rel=1e-9)


def test_no_boundary_is_rejected() -> None:
    m = Model()
    m.add_node("a", capacitance=1.0, T0=300.0)
    m.add_node("b", capacitance=1.0, T0=300.0)
    m.add_conductor("a", "b", G=1.0)
    with pytest.raises(ValueError):
        solve_steady(m)


def test_v18a_fin_nodal_order() -> None:
    """Halving the cell size should quarter the largest nodal error (p = 2).
    The worst node is the one next to the base; it enters the asymptotic
    range late, hence N = 8, 16, 32 (from N = 4 to 8, p is 1.89)."""
    orders = observed_orders([v18a_errors(n)[0] for n in V18A_NS])
    np.testing.assert_allclose(orders, 2.0, atol=V18_P_TOL)


def test_v18a_heat_rate_converges_from_below() -> None:
    """The node chain draws less heat from the base than the exact fin
    (as one node per fin does, by 12.5 %), and the gap closes as N grows."""
    gaps = [v18a_errors(n)[1] for n in (1, 2, 4, 8)]
    assert all(g < 0.0 for g in gaps)
    assert all(abs(a) > abs(b) for a, b in zip(gaps[:-1], gaps[1:], strict=True))
