"""Analytic validation cases for the steady-state solver (VALIDATION.md V-01..V-03)."""

import numpy as np
import pytest
from analytic_solutions import radiative_equilibrium

from thermal_network import Model, net_heat, solve_steady

# Remove this marker once net_heat and solve_steady are implemented.
# strict=True: an unexpected pass fails the run, so the marker cannot go stale.
pytestmark = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="solver core not implemented yet"
)

T_SPACE = 3.0  # K, deep-space sink used by the radiative cases


def test_v01_linear_chain() -> None:
    """Heater -G12- middle -G23- boundary. Series resistances, exact."""
    q, G12, G23, T_b = 10.0, 0.5, 2.0, 293.15
    m = Model()
    m.add_node("n1", capacitance=1.0, T0=300.0, q=q)
    m.add_node("n2", capacitance=1.0, T0=300.0)
    m.add_boundary("n3", T=T_b)
    m.add_conductor("n1", "n2", G12)
    m.add_conductor("n2", "n3", G23)

    T = solve_steady(m)

    T2 = T_b + q / G23
    T1 = T2 + q / G12
    np.testing.assert_allclose(T, [T1, T2, T_b], rtol=0, atol=1e-6)


def test_v02_radiative_equilibrium() -> None:
    q, R = 10.0, 0.01
    m = Model()
    m.add_node("n", capacitance=1.0, T0=300.0, q=q)
    m.add_boundary("space", T=T_SPACE)
    m.add_radiative_link("n", "space", R)

    T = solve_steady(m)

    assert T[0] == pytest.approx(radiative_equilibrium(q, R, T_SPACE), abs=1e-6)
    assert T[1] == T_SPACE


def make_mixed_model(T0: float = 300.0) -> Model:
    """V-03. Heater -G- radiator -R- space. Conduction and radiation in series."""
    m = Model()
    m.add_node("heater", capacitance=1.0, T0=T0, q=10.0)
    m.add_node("radiator", capacitance=1.0, T0=T0)
    m.add_boundary("space", T=T_SPACE)
    m.add_conductor("heater", "radiator", G=1.0)
    m.add_radiative_link("radiator", "space", R=0.01)
    return m


def expected_mixed() -> np.ndarray:
    # All 10 W pass through both links in series.
    T_rad = radiative_equilibrium(10.0, 0.01, T_SPACE)
    return np.array([T_rad + 10.0 / 1.0, T_rad, T_SPACE])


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
