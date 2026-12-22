"""Heat accounting and periodicity checks independent of the solver's own totals (D-038)."""

import numpy as np
import pytest
from models import V26_TOL, V27_TOL, v26_heat, v27_distance

from thermal_network import (
    LoadTable,
    MissionCase,
    MissionMode,
    Model,
    heat_flows,
    periodic_error,
    solve_mission,
)


def radiator():
    """Board - panel - space: conduction, then radiation, no other path."""
    m = Model()
    m.add_node("board", 4, 230)
    m.add_node("panel", 8, 230, q=1)
    m.add_boundary("space", 3)
    m.add_conductor("board", "panel", 0.5)
    m.add_radiative_link("space", "panel", 0.02)
    return m


PULSED = (MissionMode(0, "on", {"board": 12}), MissionMode(30, "off"))


@pytest.mark.parametrize("dt", [50.0, 7.0])
def test_v26_link_heat_at_any_step(dt):
    computed, expected = v26_heat(dt)
    assert computed == pytest.approx(expected, rel=V26_TOL)


def test_v27_change_per_cycle_is_not_the_distance():
    estimate, exact, change = v27_distance()
    assert estimate == pytest.approx(exact, abs=V27_TOL)
    assert exact > 10 * change


def test_periodic_chain_passes_all_input_to_space():
    m = radiator()
    r = solve_mission(m, MissionCase(300, PULSED, repeats=60), 10)
    h = heat_flows(m, r)
    board, panel = h.nodes["board"], h.nodes["panel"]
    assert h.duration_s == 300
    assert (board.internal_j, panel.internal_j) == (360, 300)
    assert board.stored_j == pytest.approx(0, abs=1e-6)
    assert board.conduction_j == pytest.approx(-360)
    assert panel.radiation_j == pytest.approx(-660)
    assert h.boundary_j["space"] == pytest.approx(660)
    # The sign follows the order of the link's nodes, here space first.
    assert [(x.a, x.kind) for x in h.links] == [("board", "conduction"), ("space", "radiation")]
    assert [x.heat_j for x in h.links] == pytest.approx([360, -660])


def test_startup_cycle_with_loads_and_a_boundary_switch():
    m = Model()
    m.add_node("part", 2, 280)
    m.add_boundary("sink", 280)
    m.add_conductor("part", "sink", 1)
    m.add_conductor("part", "sink", 1)  # parallel links stay separate
    modes = (MissionMode(0, "cold"), MissionMode(1, "hot", boundary_k={"sink": 290}))
    table = LoadTable([0, 5], {"part": [3, 3]})  # longer than the cycle
    r = solve_mission(m, MissionCase(2, modes, repeats=2), 1, table)
    # By hand: T = (2 T_prev + 2 T_sink + 3) / 4 for 1 s steps.
    np.testing.assert_allclose(r.T[:, 0], [280, 280.75, 286.125, 283.8125, 287.65625])
    first, last = heat_flows(m, r, table, cycle=0), heat_flows(m, r, table)
    assert first.nodes["part"].external_j == pytest.approx(6)
    assert first.nodes["part"].stored_j == pytest.approx(12.25)
    assert first.boundary_j["sink"] == pytest.approx(2 * (0.75 + 286.125 - 290))
    assert last.boundary_j["sink"] == pytest.approx(2 * (3.8125 + 287.65625 - 290))
    assert first.links[0].heat_j == pytest.approx(first.boundary_j["sink"] / 2)
    assert abs(first.nodes["part"].residual_j) < 1e-11
    for bad in (2, -3):
        with pytest.raises(ValueError, match="run of 2 cycles"):
            heat_flows(m, r, table, cycle=bad)


def test_missing_loads_or_wrong_model_is_an_error():
    m = radiator()
    case = MissionCase(300, PULSED)
    table = LoadTable([0, 300], {"panel": [2, 2]})
    r = solve_mission(m, case, 10, table)
    heat_flows(m, r, table)
    with pytest.raises(ValueError, match="'panel' is off by -600 J"):
        heat_flows(m, r)
    other = radiator()
    other.add_conductor("board", "panel", 0.1)
    with pytest.raises(ValueError, match="is off by"):
        heat_flows(other, r, table)
    other.add_node("extra", 1, 280)
    with pytest.raises(ValueError, match="other nodes"):
        heat_flows(other, r, table)
    with pytest.raises(ValueError, match="other nodes"):
        periodic_error(other, r)


def test_network_at_rest_closes():
    m = Model()
    m.add_node("a", 1e4, 293.15)
    m.add_node("b", 3, 293.15)
    m.add_boundary("sink", 293.15)
    m.add_conductor("a", "b", 0.7)
    m.add_radiative_link("b", "sink", 0.3)
    r = solve_mission(m, MissionCase(1e4, (MissionMode(0, "rest"),)), 1)
    assert heat_flows(m, r).boundary_j["sink"] == pytest.approx(0, abs=1e-6)
    assert max(map(abs, periodic_error(m, r).values())) < 1e-6


def test_periodic_error_with_radiation_is_first_order():
    """Compare with a run that has converged. The estimate's error falls as e^2."""
    m = radiator()

    def run(repeats):
        return solve_mission(m, MissionCase(300, PULSED, repeats=repeats), 10)

    target = run(80).T[-1]
    misses = []
    for repeats in (2, 4):
        r = run(repeats)
        start = r.T[next(s.first for s in r.spans if s.cycle == repeats - 1)]
        true = {k: target[m.index(k)] - start[m.index(k)] for k in ("board", "panel")}
        estimate = periodic_error(m, r)
        size = max(map(abs, true.values()))
        miss = max(abs(estimate[k] - true[k]) for k in true)
        assert miss < 0.05 * size
        misses.append(miss / size**2)
    assert misses[1] == pytest.approx(misses[0], rel=0.3)


def test_no_boundary_has_no_unique_periodic_state():
    m = Model()
    m.add_node("a", 1, 280)
    r = solve_mission(m, MissionCase(1, (MissionMode(0, "x"),)), 1)
    assert heat_flows(m, r).nodes["a"].stored_j == 0
    with pytest.raises(ValueError, match="no conductive or radiative path"):
        periodic_error(m, r)


def test_only_boundaries():
    m = Model()
    m.add_boundary("wall", 280)
    r = solve_mission(m, MissionCase(1, (MissionMode(0, "x"),)), 1)
    assert periodic_error(m, r) == {}
    assert heat_flows(m, r).boundary_j == {"wall": 0}
