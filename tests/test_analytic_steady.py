"""Analytic validation cases for the steady-state solver (VALIDATION.md V-01..V-03).

The cases themselves (models and expected solutions) are defined in models.py,
shared with scripts/update_validation.py.
"""

import numpy as np
import pytest
from models import (
    T_SPACE,
    expected_mixed,
    expected_v01,
    expected_v02,
    make_mixed_model,
    make_v01_model,
    make_v02_model,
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
