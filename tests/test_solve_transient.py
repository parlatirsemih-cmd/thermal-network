"""Behaviour of solve_transient beyond the analytic cases: contract and edge cases (D-011)."""

import numpy as np
import pytest
from models import make_mixed_model

import thermal_network.solvers as solvers
from thermal_network import CircularOrbit, LoadTable, Model, solve_transient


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


@pytest.mark.filterwarnings("ignore::thermal_network.InputWarning")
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


def test_jump_inside_a_step_puts_in_exact_energy() -> None:
    """Closed system, load jumping off in the middle of a step: the stored
    energy sum C_i T_i must grow by exactly the integral of all loads."""
    m = Model()
    m.add_node("a", capacitance=100.0, T0=300.0, q=1.0)
    m.add_node("b", capacitance=300.0, T0=250.0)
    m.add_conductor("a", "b", G=0.5)
    m.add_radiative_link("a", "b", R=0.02)
    # 20 W on "b" until t = 35 s (inside the step [30, 40]), then 0.
    loads = LoadTable([0.0, 35.0, 35.0, 100.0], {"b": [20.0, 20.0, 0.0, 0.0]})
    C = m.capacitances()

    t, T = solve_transient(m, t_end=100.0, dt=10.0, loads=loads)

    table_energy = 20.0 * np.minimum(t, 35.0)
    np.testing.assert_allclose(T @ C, C @ T[0] + 1.0 * t + table_energy, rtol=1e-12)


def test_constant_table_equals_constant_load() -> None:
    with_q = Model()
    with_q.add_node("n", capacitance=50.0, T0=300.0, q=4.0)
    with_q.add_boundary("b", T=280.0)
    with_q.add_conductor("n", "b", G=0.2)

    without_q = Model()
    without_q.add_node("n", capacitance=50.0, T0=300.0)
    without_q.add_boundary("b", T=280.0)
    without_q.add_conductor("n", "b", G=0.2)
    loads = LoadTable([0.0, 200.0], {"n": [4.0, 4.0]})

    _, T1 = solve_transient(with_q, t_end=200.0, dt=10.0)
    _, T2 = solve_transient(without_q, t_end=200.0, dt=10.0, loads=loads)
    np.testing.assert_allclose(T2, T1, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("loads", "match"),
    [
        (LoadTable([0.0, 10.0], {"nowhere": [1.0, 1.0]}), "unknown node"),
        (LoadTable([0.0, 10.0], {"space": [1.0, 1.0]}), "boundary node"),
        (LoadTable([0.0, 5.0], {"heater": [1.0, 1.0]}), "covers"),
        (LoadTable([1.0, 10.0], {"heater": [1.0, 1.0]}), "covers"),
    ],
)
def test_bad_load_tables_rejected(loads: LoadTable, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        solve_transient(make_mixed_model(), t_end=10.0, dt=1.0, loads=loads)


def radiator_with_table(period: float) -> tuple[Model, LoadTable]:
    """One node radiating to space, with a constant 4 W table over [0, period]."""
    m = Model()
    m.add_node("plate", capacitance=100.0, T0=300.0)
    m.add_boundary("space", T=3.0)
    m.add_radiative_link("plate", "space", R=0.01)
    return m, LoadTable([0.0, period], {"plate": [4.0, 4.0]})


@pytest.mark.parametrize(
    ("altitude_km", "n", "T_end"),
    [
        (400, 360, 290.2672),
        (600, 180, 290.2148),
        (600, 360, 290.2090),
        (700, 180, 290.1882),
        (700, 360, 290.1825),
    ],
)
def test_run_ends_with_its_load_table_despite_rounding(
    altitude_km: int, n: int, T_end: float
) -> None:
    """n * (P / n) exceeds P by 9e-13 s at 600 and 700 km, not at 400 km."""
    period = CircularOrbit(altitude_km * 1e3, 0.0).period
    dt = period / n
    m, loads = radiator_with_table(period)

    t, T = solve_transient(m, t_end=n * dt, dt=dt, loads=loads)

    assert t[-1] == period
    assert T[-1, 0] == pytest.approx(T_end, abs=5e-5)
    t_exact, T_exact = solve_transient(m, t_end=period, dt=dt, loads=loads)
    np.testing.assert_array_equal(t, t_exact)
    np.testing.assert_array_equal(T, T_exact)


@pytest.mark.parametrize("steps", [361, 360 * (1.0 + 1e-10)])
def test_run_longer_than_its_load_table_rejected(steps: float) -> None:
    """One step too many, and a relative 1e-10: both are more than rounding."""
    period = CircularOrbit(600e3, 0.0).period
    dt = period / 360
    m, loads = radiator_with_table(period)
    with pytest.raises(ValueError, match="covers"):
        solve_transient(m, t_end=steps * dt, dt=dt, loads=loads)


@pytest.mark.filterwarnings("ignore::thermal_network.InputWarning")
def test_no_temperature_below_zero_kelvin() -> None:
    """A node at 0 K that loses heat has no physical state: an error, not a
    silently accepted -5e-7 K (setting it to 0 would break the energy
    balance)."""
    m = Model()
    m.add_node("cold", capacitance=1.0, T0=0.0, q=-5e-7)
    with pytest.raises(RuntimeError, match="below 0 K"):
        solve_transient(m, t_end=1.0, dt=1.0)


def cooling_model() -> Model:
    m = Model()
    m.add_boundary("wall", T=300.0)
    m.add_node("cooler", capacitance=100.0, T0=300.0, q=-5.0)
    m.add_conductor("cooler", "wall", G=0.01)
    return m


@pytest.mark.parametrize("dt", [10.0, 10_000.0])
def test_exact_cooling_limit_even_if_one_implicit_step_gives_50_kelvin(dt: float) -> None:
    with pytest.raises(RuntimeError, match=r"cooler.*below 0 K.*9162\.90.*check its loads") as e:
        solve_transient(cooling_model(), t_end=10_000.0, dt=dt)
    assert "smaller dt" not in str(e.value)


def test_negative_equilibrium_allows_a_short_run_and_compensating_loads() -> None:
    limit = 10_000.0 * np.log(2.5)
    _, T = solve_transient(cooling_model(), t_end=limit, dt=limit / 100)
    assert T[-1, 1] > 0.0  # backward Euler cools too slowly
    table = LoadTable([0, 20_000], {"cooler": [5, 5]})
    _, T = solve_transient(cooling_model(), t_end=20_000, dt=1000, loads=table)
    np.testing.assert_allclose(T, 300.0)


def test_only_coupled_neighbour_can_supply_the_heat() -> None:
    m = Model()
    m.add_node("source", capacitance=100.0, T0=300.0, q=5.0)
    m.add_node("cooler", capacitance=10.0, T0=250.0, q=-5.0)
    m.add_conductor("cooler", "source", G=0.1)
    _, T = solve_transient(m, t_end=10_000, dt=1000)
    np.testing.assert_allclose(T[-1], [300.0, 250.0])


def test_coupled_cooling_failure_reports_limited_node_and_time() -> None:
    m = Model()
    m.add_node("other", capacitance=100.0, T0=300.0)
    m.add_node("cooler", capacitance=1.0, T0=300.0)
    m.add_conductor("cooler", "other", G=0.001)
    loads = LoadTable([0, 100, 100, 200], {"cooler": [0, 0, -5, -5]})
    with pytest.raises(RuntimeError, match=r"time step 2.*cooler.*may have no physical solution"):
        solve_transient(m, t_end=200, dt=100, loads=loads)


@pytest.mark.parametrize("initial", [100.0, 1000.0])
def test_isolated_node_reaching_exact_zero_is_allowed(initial: float) -> None:
    m = Model()
    m.add_node("cooler", capacitance=1, T0=initial, q=-1.0)
    _, T = solve_transient(m, t_end=initial, dt=initial)
    assert T[-1, 0] == pytest.approx(0.0)
