"""Sampled thermostats, their faults, energy accounting and cutoff (D-039, D-045)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from models import V28_TOL, V28B_TOL, V30_TOL, v28_errors, v28b_duty, v30_errors

from thermal_network import (
    Cutoff,
    Heater,
    MissionCase,
    MissionMode,
    Model,
    heat_flows,
    periodic_error,
    solve_mission,
)

HEATER = Heater("h", "plate", "sensor", 10, 285, 287, sample_s=20)


def plate():
    """The heater warms the plate, the thermostat reads a small sensor on it."""
    m = Model()
    m.add_node("plate", 200, 280)
    m.add_node("sensor", 5, 280)
    m.add_boundary("wall", 250)
    m.add_conductor("plate", "sensor", 0.2)
    m.add_conductor("plate", "wall", 0.1)
    return m


def hold(period, repeats=1):
    return MissionCase(period, (MissionMode(0, "hold"),), repeats=repeats)


def test_v28_against_exact_exponentials():
    error, switches = v28_errors()
    assert error < V28_TOL
    assert switches > 20


def test_v28b_duty_cycle():
    duty, exact = v28b_duty()
    assert duty == pytest.approx(exact, rel=V28B_TOL)


def test_switching_rule_and_inclusive_limits():
    assert [HEATER.command(T, False) for T in (284, 285, 286, 287, 288)] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert [HEATER.command(T, True) for T in (285, 286, 287)] == [True, True, False]
    assert replace(HEATER, fault="on").command(400, False)
    assert not replace(HEATER, fault="off").command(100, True)


def test_commands_follow_the_sensor_at_every_reading():
    m = plate()
    r = solve_mission(m, hold(3000), 5, heaters=[HEATER])
    sensor = m.index("sensor")
    on = False
    states = []
    for k in np.flatnonzero(np.isclose(r.t % 20, 0) | np.isclose(r.t % 20, 20))[:-1]:
        on = HEATER.command(r.T[k, sensor], on)
        state = next(s for s in r.spans if s.first <= k < s.last)
        assert bool(state.heaters_on) == on
        states.append(on)
    assert len(states) == 150
    assert 5 < np.count_nonzero(np.diff(states)) < 60
    # Readings alone do not split the spans: one span per command.
    assert all(a.heaters_on != b.heaters_on for a, b in zip(r.spans[:-1], r.spans[1:], strict=True))


def test_heat_is_accounted_per_heater_and_per_node():
    m = plate()
    second = Heater("trim", "plate", "plate", 1, 300, 310, sample_s=50)  # stays on
    r = solve_mission(m, hold(1000, repeats=2), 5, heaters=[HEATER, second])
    on_time = sum(r.t[s.last] - r.t[s.first] for s in r.spans if "h" in s.heaters_on)
    assert r.heater_j == pytest.approx({"h": 10 * on_time, "trim": 2000})
    assert r.internal_j == {"plate": 0, "sensor": 0}
    cycles = [heat_flows(m, r, cycle=k) for k in (0, 1)]
    assert sum(c.heater_j["h"] for c in cycles) == pytest.approx(r.heater_j["h"])
    assert cycles[1].nodes["plate"].heater_j == pytest.approx(sum(cycles[1].heater_j.values()))
    assert cycles[1].nodes["sensor"].heater_j == 0
    assert abs(cycles[1].nodes["plate"].residual_j) < 1e-6
    assert m.nodes[0].q == 0


def test_faults():
    m = plate()
    stuck_on = solve_mission(m, hold(1000), 5, heaters=[replace(HEATER, fault="on")])
    assert stuck_on.heater_j["h"] == pytest.approx(10_000)
    assert stuck_on.T[-1, 0] > 300
    stuck_off = solve_mission(m, hold(1000), 5, heaters=[replace(HEATER, fault="off")])
    np.testing.assert_allclose(stuck_off.T[-1], solve_mission(m, hold(1000), 5).T[-1], atol=1e-9)


def test_command_survives_modes_and_restarts_reading_each_cycle():
    """110 s cycle: readings at 0, 20, ..., 100 s of every cycle, not every 20 s of the run."""
    m = plate()
    case = MissionCase(110, (MissionMode(0, "a"), MissionMode(30, "b")), repeats=2)
    band = replace(HEATER, on_below_k=270, off_above_k=300, initially_on=True)
    r = solve_mission(m, case, 1000, heaters=[band])
    assert all(s.heaters_on == ("h",) for s in r.spans)  # inside the band: kept
    assert [s.mode.name for s in r.spans] == ["a", "b", "a", "b"]
    expected = [0, 20, 30, 40, 60, 80, 100]
    np.testing.assert_allclose(r.t, [*expected, *(110 + t for t in expected), 220])


def test_reading_shares_the_time_of_a_mode_switch():
    """3 x 0.1 is 0.30000000000000004. It must not create a 6e-17 s step."""
    m = plate()
    case = MissionCase(1, (MissionMode(0, "a"), MissionMode(0.3, "b")))
    r = solve_mission(m, case, 1, heaters=[replace(HEATER, sample_s=0.1)])
    assert len(r.t) == 11
    assert np.diff(r.t).min() > 0.09


def test_periodic_error_needs_a_repeated_pattern():
    m = plate()
    # The heater's own rhythm does not fit the cycle.
    r = solve_mission(m, hold(700, repeats=12), 5, heaters=[HEATER])
    with pytest.raises(ValueError, match="switched differently in the last two cycles"):
        periodic_error(m, r)
    with pytest.raises(ValueError, match="switched differently"):
        periodic_error(m, solve_mission(m, hold(700), 5, heaters=[HEATER]))
    # Stuck on, the pattern is fixed: 250 K + 10 W / 0.1 W/K.
    r = solve_mission(m, hold(700, repeats=1), 5, heaters=[replace(HEATER, fault="on")])
    assert periodic_error(m, r)["plate"] == pytest.approx(350 - 280)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"power_w": 0}, "power_w"),
        ({"on_below_k": 287}, "below off_above_k"),
        ({"sample_s": -1}, "sample_s"),
        ({"fault": "open"}, "fault"),
        ({"name": " "}, "name"),
    ],
)
def test_invalid_heaters(change, message):
    with pytest.raises(ValueError, match=message):
        replace(HEATER, **change)


@pytest.mark.parametrize(
    "heaters,message",
    [
        ([HEATER, HEATER], "unique"),
        ([replace(HEATER, sensor="nowhere")], "unknown node 'nowhere'"),
        ([replace(HEATER, node="wall")], "'wall' is a boundary"),
        ([replace(HEATER, sample_s=101)], "not read within one cycle"),
        ([replace(HEATER, cutoff=Cutoff("wall", 300, 290))], "'wall' is a boundary"),
    ],
)
def test_heaters_must_fit_the_model(heaters, message):
    with pytest.raises(ValueError, match=message):
        solve_mission(plate(), hold(100), 5, heaters=heaters)


def test_v30_a_stuck_heater_cycles_on_its_cutoff():
    error, switches, hottest = v30_errors()
    assert error < V30_TOL
    assert switches > 5
    assert 300 <= hottest < 300.2  # above the opening temperature by at most one sample


def test_cutoff_rule_and_inclusive_limits():
    c = Cutoff("plate", 300, 290)
    assert [c.is_closed(T, True) for T in (289, 299, 300)] == [True, True, False]
    assert [c.is_closed(T, False) for T in (290, 291, 300)] == [True, False, False]


def test_cutoff_reads_its_own_sensor_and_protects_against_a_stuck_heater():
    """The thermostat's sensor lags behind the plate, which carries the cutoff."""
    m = plate()
    stuck = replace(HEATER, fault="on", sample_s=5)
    bare = solve_mission(m, hold(4000), 5, heaters=[stuck])
    safe = solve_mission(
        m, hold(4000), 5, heaters=[replace(stuck, cutoff=Cutoff("plate", 300, 295))]
    )
    assert bare.T[:, 0].max() > 330
    assert 300 <= safe.T[:, 0].max() < 300 + 10 * 5 / 200  # one sample at 10 W into 200 J/K
    np.testing.assert_allclose(safe.T[safe.spans[0].first : safe.spans[0].last, 0],
                               bare.T[: safe.spans[0].last, 0], atol=1e-9)  # fmt: skip
    assert safe.heater_j["h"] < bare.heater_j["h"]
    flows = heat_flows(m, safe)
    assert flows.heater_j["h"] == pytest.approx(safe.heater_j["h"])


def test_a_cutoff_above_the_band_changes_nothing():
    m = plate()
    plain = solve_mission(m, hold(3000), 5, heaters=[HEATER])
    safe = solve_mission(
        m, hold(3000), 5, heaters=[replace(HEATER, cutoff=Cutoff("plate", 340, 330))]
    )
    np.testing.assert_array_equal(plain.T, safe.T)


def test_a_stuck_heater_with_a_cutoff_has_no_fixed_pattern():
    stuck = replace(HEATER, fault="on", cutoff=Cutoff("plate", 300, 295))
    r = solve_mission(plate(), hold(700, repeats=12), 5, heaters=[stuck])
    with pytest.raises(ValueError, match="switched differently"):
        periodic_error(plate(), r)


@pytest.mark.parametrize(
    "make,message",
    [
        (lambda: Cutoff("plate", 290, 290), "below open_above_k"),
        (lambda: Cutoff("plate", float("nan"), 290), "open_above_k"),
        (lambda: replace(HEATER, cutoff=Cutoff("sensor", 287, 280)), "above off_above_k"),
    ],
)
def test_invalid_cutoffs(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_3u_battery_heater_example():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    try:
        import cubesat_heater as example
    finally:
        sys.path.pop(0)
    setup = example.scenario("cold_olr")
    bare = example.study(*setup, replace(example.HEATER, fault="off"), steps=90)
    held = example.study(*setup, example.HEATER, steps=90)
    assert bare["battery_max"] < 0 < held["battery_min"]
    assert held["stack_min"] < -20  # the battery heater does not rescue the stack
    assert held["wh"] * 3600 < 0.70 * example.HEATER.power_w * setup[2]  # duty cycle
    assert held["wh_first_half"] == pytest.approx(held["wh_second_half"], rel=0.01)
