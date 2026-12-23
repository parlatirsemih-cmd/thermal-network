"""Newton's method for the periodic state of a cycle (D-049)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from models import V31_C, V31_TOL, v31_plates, v31_ranges

import thermal_network.periodic as periodic
from thermal_network import (
    Allowance,
    CircularOrbit,
    Environment,
    LoadTable,
    MissionCase,
    MissionMode,
    Model,
    Requirement,
    Surface,
    assess,
    heat_flows,
    orbital_loads,
    periodic_error,
    solve_mission,
    solve_periodic,
)

CASE = MissionCase(1000.0, (MissionMode(0.0, "on", {"a": 8.0}), MissionMode(300.0, "off")))


def slow(C: float = 1e6) -> Model:
    """tau = C / G, a thousand cycles by default."""
    m = Model()
    m.add_node("a", C, 200.0)
    m.add_boundary("sink", 280.0)
    m.add_conductor("a", "sink", 1.0)
    return m


def test_v31_two_radiating_plates() -> None:
    for name, (cold, hot, exact_cold, exact_hot) in v31_ranges().items():
        assert abs(cold - exact_cold) < V31_TOL and abs(hot - exact_hot) < V31_TOL, name


def test_the_error_of_v31_is_the_time_step_alone() -> None:
    """First order: a tenth of the step leaves a tenth of the error."""
    errors = [abs(v31_ranges(dt)["thin"][0] - v31_ranges(dt)["thin"][2]) for dt in (60.0, 6.0)]
    assert errors[0] / errors[1] == pytest.approx(10.0, rel=0.05)


def count_cycles(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return solve_mission(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(periodic, "solve_mission", counted)
    return calls


def test_few_cycles_where_repetition_stops_too_early(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = count_cycles(monkeypatch)
    m, case = v31_plates()
    best = solve_periodic(m, case, 20.0)
    assert len(calls) == 4
    # repeat until the temperatures change by less than 0.01 K per cycle
    previous = None
    cycles = 0
    while cycles < 100:
        cycles += 1
        run = solve_mission(m, case, 20.0)
        if previous is not None and np.abs(run.T - previous).max() < 0.01:
            break
        previous = run.T
        m.nodes = [n if n.boundary else replace(n, T0=run.T[-1, m.index(n.name)]) for n in m.nodes]
    assert cycles == 48
    assert np.abs(run.T - best.T).max() == pytest.approx(0.094, abs=0.001)


def test_a_linear_node_is_periodic_after_one_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closed form of the backward Euler recursion, tau = 1000 cycles."""
    calls = count_cycles(monkeypatch)
    m, dt = slow(), 10.0
    run = solve_periodic(m, CASE, dt, tol=1e-9)
    assert len(calls) == 2
    r = 1.0 / (1.0 + dt / 1e6)  # what one step leaves of a difference to the sink
    gain = 8.0 * (1.0 - r**30) * r**70  # rise at the end of a cycle that starts at the sink
    assert run.T[0, 0] - 280.0 == pytest.approx(gain / (1.0 - r**100), rel=1e-9)


def test_the_cycle_closes_and_stores_nothing() -> None:
    m, case = v31_plates()
    run = solve_periodic(m, case, 20.0)
    assert np.abs(run.T[-1] - run.T[0]).max() < 1e-4
    assert run.spans[-1].cycle == 0
    for node in heat_flows(m, run).nodes.values():
        assert abs(node.stored_j) < 1e-4 * V31_C["thick"]


def test_initial_temperatures_and_repeats_do_not_matter() -> None:
    m, case = v31_plates()
    a = solve_periodic(m, case, 20.0)
    m.nodes = [n if n.boundary else replace(n, T0=150.0) for n in m.nodes]
    before = list(m.nodes)
    b = solve_periodic(m, replace(case, repeats=7), 20.0)
    assert m.nodes == before  # the model of the caller is not changed
    np.testing.assert_allclose(a.T, b.T, atol=1e-6)
    np.testing.assert_array_equal(a.t, b.t)


def test_modes_boundaries_and_orbital_loads_against_repetition() -> None:
    orbit = CircularOrbit(400e3, 20.0)
    m = Model()
    m.add_node("panel", 300.0, 280.0)
    m.add_node("box", 900.0, 280.0, q=1.0)
    m.add_boundary("space", 3.0)
    m.add_boundary("host", 290.0)
    m.add_conductor("panel", "box", 0.5)
    m.add_conductor("box", "host", 0.1)
    surface = Surface("panel", 0.03, 0.8, 0.8, (0.0, 0.0, 1.0))
    surface.add_to(m)
    env = Environment(1361.0, 240.0, 0.3, source_altitude=30e3)
    loads = orbital_loads(orbit, [surface], env, orbit.period)
    case = MissionCase(
        orbit.period,
        (
            MissionMode(0.0, "idle"),
            MissionMode(1000.0, "work", {"box": 9.0}, {"host": 310.0}),
            MissionMode(1700.0, "idle"),
        ),
    )
    dt = orbit.period / 180
    run = solve_periodic(m, case, dt, loads)
    many = solve_mission(m, replace(case, repeats=40), dt, loads)
    assert max(map(abs, periodic_error(m, many).values())) < 1e-6
    last = many.T[-len(run.t) :]
    np.testing.assert_allclose(run.T, last, atol=1e-5)


def test_one_periodic_cycle_is_enough_for_a_verdict() -> None:
    m, case = v31_plates()
    run, finer = (solve_periodic(m, case, dt) for dt in (20.0, 10.0))
    limit = Requirement("MIN", "thin", "test", lower_k=250.0)
    (a,) = assess(m, run, [limit], {"MIN": Allowance(5.0, "test")}, finer=finer)
    assert a.verdict == "pass"
    assert a.numerical_k is not None
    cold, _, exact, _ = v31_ranges(20.0)["thin"]
    assert abs(cold - exact) < a.numerical_k < 0.5


def test_boundary_nodes_only() -> None:
    m = Model()
    m.add_boundary("wall", 300.0)
    case = MissionCase(10.0, (MissionMode(0.0, "on"),))
    assert np.all(solve_periodic(m, case, 1.0).T == 300.0)


def test_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    for tol in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            solve_periodic(slow(), CASE, 10.0, tol=tol)
    free = Model()
    free.add_node("a", 100.0, 280.0)
    free.add_boundary("sink", 280.0)
    with pytest.raises(ValueError, match="path to any boundary"):
        solve_periodic(free, CASE, 10.0)
    with pytest.raises(ValueError, match="outside the load table"):
        solve_periodic(slow(), CASE, 10.0, LoadTable([0.0, 500.0], {"a": [1.0, 1.0]}))
    cold = MissionCase(1000.0, (MissionMode(0.0, "on", {"a": 0.0}), MissionMode(300.0, "off")))
    drain = LoadTable([0.0, 1000.0], {"a": [-400.0, -400.0]})
    with pytest.raises((ValueError, RuntimeError), match="0 K"):
        solve_periodic(slow(), cold, 10.0, drain)
    monkeypatch.setattr(periodic, "MAX_CYCLES", 1)
    with pytest.raises(RuntimeError, match="after 1 cycles: node 'thi"):
        solve_periodic(*v31_plates(), 20.0)
