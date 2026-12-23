"""Regression cases for the public thermal_network API. No model files required."""

import pytest

from thermal_network import (
    LoadTable,
    MissionCase,
    MissionMode,
    Model,
    heat_flows,
    periodic_error,
    solve_mission,
)


def fixed(period):
    return MissionCase(period, (MissionMode(0, "fixed"),))


def test_balanced_through_flow():
    m = Model()
    m.add_node("tab", 0.1, 290 + 22 / 3)
    m.add_boundary("cold", 290)
    m.add_boundary("hot", 301)
    m.add_conductor("tab", "cold", 1)
    m.add_conductor("tab", "hot", 2)
    r = solve_mission(m, fixed(86400), 60)
    h = heat_flows(m, r)
    assert h.boundary_j["cold"] == pytest.approx(633600, abs=1e-6)
    assert h.boundary_j["hot"] == pytest.approx(-633600, abs=1e-6)
    assert h.nodes["tab"].stored_j == pytest.approx(0, abs=1e-9)


def test_small_load_cannot_hide_behind_large_heater():
    m = Model()
    m.add_node("heater", 100, 310, q=100)
    m.add_node("sensor", 0.01, 300)
    m.add_boundary("sink", 300)
    m.add_conductor("heater", "sink", 10)
    m.add_conductor("sensor", "sink", 0.00001)
    loads = LoadTable([0, 1000], {"sensor": [0.0001, 0.0001]})
    r = solve_mission(m, fixed(1000), 10, loads)
    assert r.T[-1, 1] > 306
    assert heat_flows(m, r, loads).nodes["sensor"].external_j == pytest.approx(0.1)
    with pytest.raises(ValueError, match="sensor"):
        heat_flows(m, r)


def test_negative_kelvin_at_periodic_state():
    m = Model()
    m.add_node("cooler", 100, 300, q=-5)
    m.add_boundary("wall", 300)
    m.add_conductor("cooler", "wall", 0.01)
    r = solve_mission(m, fixed(1000), 10)
    assert r.T[-1, 0] > 250
    with pytest.raises(ValueError, match="below 0 K"):
        periodic_error(m, r)


def test_nonphysical_midcycle_despite_positive_endpoints():
    m = Model()
    m.add_node("part", 1, 100, q=-10)
    m.add_boundary("sink", 2)
    m.add_conductor("part", "sink", 1)
    case = MissionCase(2, (MissionMode(0, "cool"), MissionMode(1, "heat", {"part": 10})))
    r = solve_mission(m, case, 1)
    # Backward Euler gives T1 = (T0 - 8)/2, T2 = (T1 + 12)/2.
    # The formal periodic solution has T0=16/3, T1=-4/3.
    with pytest.raises(ValueError, match="below 0 K"):
        periodic_error(m, r)


@pytest.mark.filterwarnings("ignore::thermal_network.InputWarning")
def test_zero_kelvin_radiative_equilibrium():
    m = Model()
    m.add_node("plate", 10, 0)
    m.add_boundary("sink", 0)
    m.add_radiative_link("plate", "sink", 0.01)
    r = solve_mission(m, fixed(10), 1)
    assert periodic_error(m, r) == {"plate": 0.0}


@pytest.mark.parametrize("elsewhere", [False, True])
def test_radiation_does_not_switch_off_the_zero_kelvin_check(elsewhere):
    m = Model()
    m.add_node("cooler", 1000, 300, q=-5)
    m.add_node("panel", 100, 280, q=5)
    m.add_boundary("wall", 300)
    m.add_boundary("space", 3)
    m.add_conductor("cooler", "wall", 0.01)
    m.add_radiative_link("panel", "space", 0.02)
    if not elsewhere:
        m.add_radiative_link("cooler", "space", 1e-6)
    r = solve_mission(m, fixed(100), 10)
    with pytest.raises(ValueError, match="estimate below 0 K at node 'cooler'.*more cycles"):
        periodic_error(m, r)


@pytest.mark.parametrize("G", [1e-2, 1e-3, 1e-4])
def test_slow_cooling_to_a_zero_kelvin_sink_is_valid(G):
    """The periodic state is 0 K itself. Rounding may put the estimate just below."""
    m = Model()
    m.add_node("part", 1e4, 300)
    m.add_boundary("sink", 0)
    m.add_conductor("part", "sink", G)
    r = solve_mission(m, fixed(10), 0.2)
    assert periodic_error(m, r)["part"] == pytest.approx(-300, abs=1e-3)


def test_distance_lost_in_rounding_is_an_error():
    m = Model()
    m.add_node("part", 1e6, 300)
    m.add_boundary("wall", 280)
    m.add_conductor("part", "wall", 1e-8)
    with pytest.raises(ValueError, match="change too little over one cycle"):
        periodic_error(m, solve_mission(m, fixed(1), 0.1))


@pytest.mark.filterwarnings("ignore::thermal_network.InputWarning")
def test_coupled_nodes_at_rest_at_zero_kelvin():
    m = Model()
    m.add_node("a", 1, 0)
    m.add_node("b", 1, 0)
    m.add_node("warm", 10, 290)
    m.add_boundary("space", 0)
    m.add_boundary("wall", 280)
    m.add_conductor("a", "b", 0.1)
    m.add_radiative_link("b", "space", 0.1)
    m.add_conductor("warm", "wall", 0.5)
    e = periodic_error(m, solve_mission(m, fixed(10), 1))
    assert e == {"a": 0, "b": 0, "warm": pytest.approx(-10)}
