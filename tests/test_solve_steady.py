"""Behaviour of solve_steady beyond the analytic cases: input checks, errors (D-010)
and step control (D-009)."""

import numpy as np
import pytest
from models import make_complex_model, make_mixed_model

from thermal_network import SIGMA, Model, net_heat, solve_steady


def test_complex_model_reaches_energy_balance() -> None:
    m = make_complex_model()
    T = solve_steady(m)
    Q = net_heat(m, T)
    boundary = m.boundary_mask()
    assert np.abs(Q[~boundary]).max() < 1e-8
    assert Q[boundary].sum() == pytest.approx(m.loads().sum(), rel=1e-9)


def test_boundary_entries_of_guess_are_ignored_and_guess_is_not_modified() -> None:
    m = make_mixed_model()
    guess = np.array([300.0, 300.0, 999.0])  # 999 K for the 3 K boundary: ignored
    T = solve_steady(m, T_guess=guess)
    assert T[2] == 3.0
    np.testing.assert_array_equal(guess, [300.0, 300.0, 999.0])


def test_isolated_subnetwork_is_rejected_with_node_names() -> None:
    m = make_mixed_model()
    m.add_node("lid", capacitance=1.0, T0=300.0)
    m.add_node("hinge", capacitance=1.0, T0=300.0)
    m.add_conductor("lid", "hinge", G=1.0)  # linked to each other, not to a boundary
    with pytest.raises(ValueError, match="'lid', 'hinge'"):
        solve_steady(m)


@pytest.mark.parametrize("bad", [0.0, -10.0, np.nan])
def test_invalid_guess_rejected(bad: float) -> None:
    m = make_mixed_model()
    with pytest.raises(ValueError, match="T_guess"):
        solve_steady(m, T_guess=np.array([300.0, bad, 3.0]))


def test_non_convergence_reports_worst_node() -> None:
    m = make_mixed_model()
    with pytest.raises(RuntimeError, match="did not converge in 2 iterations") as info:
        solve_steady(m, T_guess=np.full(3, 50.0), max_iter=2)
    assert "at node 'radiator'" in str(info.value) or "at node 'heater'" in str(info.value)


def make_cold_hot_model() -> Model:
    """A cold node radiating with a hot neighbour. While "cold" is cold, its own
    slope 4 sigma R T^3 is ~0 and the Jacobian is nearly singular, so far from
    the solution the Newton step for "cold" is huge and meaningless (D-009)."""
    m = Model()
    m.add_node("cold", capacitance=1.0, T0=300.0, q=1.0)
    m.add_node("hot", capacitance=1.0, T0=300.0)
    m.add_boundary("base", T=100.0)
    m.add_radiative_link("cold", "hot", R=0.01)
    m.add_conductor("hot", "base", G=1.0)
    return m


@pytest.mark.parametrize("T_cold", [30.0, 60.0, 100.0, 150.0])
@pytest.mark.parametrize("T_hot", [200.0, 300.0, 500.0, 750.0])
def test_cold_node_next_to_hot_node(T_cold: float, T_hot: float) -> None:
    """Scaling the whole Newton step by one factor (rejected, see D-009) fails on
    12 of these 16 guesses; per-node limits converge on all of them."""
    m = make_cold_hot_model()
    T = solve_steady(m, T_guess=np.array([T_cold, T_hot, 100.0]))
    T_hot_exact = 100.0 + 1.0 / 1.0  # all 1 W leaves through G = 1 W/K
    T_cold_exact = (T_hot_exact**4 + 1.0 / (SIGMA * 0.01)) ** 0.25
    np.testing.assert_allclose(T, [T_cold_exact, T_hot_exact, 100.0], rtol=0, atol=1e-6)


def test_model_of_boundaries_only_returns_their_temperatures() -> None:
    """Nothing to solve: the fixed temperatures, as solve_transient does."""
    m = Model()
    m.add_boundary("b", T=300.0)
    np.testing.assert_array_equal(solve_steady(m), [300.0])


def test_excessive_cooling_identifies_node_and_load() -> None:
    m = Model()
    m.add_boundary("wall", T=300.0)
    m.add_node("cooler", capacitance=100.0, T0=300.0, q=-5.0)
    m.add_conductor("cooler", "wall", G=0.01)
    with pytest.raises(
        RuntimeError, match=r"cooler.*0 K.*no physical solution.*check its loads"
    ) as e:
        solve_steady(m)
    assert "better T_guess" not in str(e.value)


@pytest.mark.parametrize("target", [0.0, 1e-6])
def test_repeated_halving_can_reach_a_valid_cold_root(target: float) -> None:
    m = Model()
    m.add_node("cooler", capacitance=100.0, T0=300.0, q=target - 300.0)
    m.add_boundary("wall", T=300.0)
    m.add_conductor("cooler", "wall", G=1.0)
    if target > 0.0:
        with pytest.raises(RuntimeError, match="did not converge") as e:
            solve_steady(m, max_iter=5)
        assert "no physical solution" not in str(e.value)
    assert solve_steady(m)[0] == pytest.approx(target, abs=1e-9)


def test_zero_root_verified_against_power_balance() -> None:
    m = Model()
    m.add_node("cooler", 100.0, 300.0, q=-0.003 * 300)
    m.add_boundary("wall", T=300.0)
    m.add_conductor("cooler", "wall", G=0.003)
    assert solve_steady(m)[0] == 0.0
