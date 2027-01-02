"""Margins, breaches and verdicts of temperature requirements (D-043)."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from models import (
    V27B_TOL,
    V29,
    V29_TOL,
    V29B_TOL,
    v27b_distance,
    v27b_runs,
    v29_assessment,
    v29_exact,
    v29_runs,
)

from thermal_network import (
    Allowance,
    Assessment,
    Heater,
    LoadTable,
    MissionCase,
    MissionMode,
    MissionResult,
    Model,
    Requirement,
    assess,
    governing_case,
    solve_mission,
    solve_periodic,
)

ONE = {"T-1": Allowance(1.0, "test")}
ZERO = {"T-1": Allowance(0.0, "test")}


def constant(T: float = 300.0) -> tuple[Model, MissionResult, MissionResult]:
    """A node at rest at the sink temperature: exact at any step."""
    m = Model()
    m.add_node("part", 10.0, T)
    m.add_boundary("sink", T)
    m.add_conductor("part", "sink", 1.0)
    case = MissionCase(10.0, (MissionMode(0.0, "on"),), repeats=2)
    return m, solve_mission(m, case, 1.0), solve_mission(m, case, 0.5)


def limits(lower: float | None = None, upper: float | None = None, **more) -> Requirement:
    return Requirement("T-1", "part", "test", lower, upper, **more)


def ramp(points: list[tuple[float, float]], modes: tuple[MissionMode, ...], **case) -> tuple:
    """An isolated node driven along straight lines, which backward Euler follows exactly."""
    t = [p[0] for p in points]
    slope = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(points, points[1:], strict=False)]
    m = Model()
    m.add_node("part", 1.0, points[0][1])
    times = sorted([*t, *t[1:-1]])
    table = LoadTable(times, {"part": [q for q in slope for _ in (0, 1)]})
    mission = MissionCase(t[-1], modes, **case)
    return m, *(solve_mission(m, mission, dt, table) for dt in (2.0, 1.0))


# --- V-29: numbers against the exact periodic solution


def test_v29_margins_and_breaches() -> None:
    a = v29_assessment()
    lower, upper, breaches = v29_exact()
    assert a.margin_lower_k == pytest.approx(lower, abs=V29_TOL)
    assert a.margin_upper_k == pytest.approx(upper, abs=V29_TOL)
    np.testing.assert_allclose(
        np.array(a.breaches) - 11 * V29["period"], breaches, atol=V29B_TOL, rtol=0
    )
    assert a.breach_s == pytest.approx(sum(e - s for s, e in breaches), abs=3 * V29B_TOL)
    assert a.verdict == "fail"
    assert a.worst_at_s == pytest.approx(11 * V29["period"] + V29["on"])  # hottest at switch-off


@pytest.mark.parametrize("dt", [20.0, 5.0, 1.0])
def test_the_numerical_error_covers_the_actual_one(dt: float) -> None:
    a = v29_assessment(dt)
    lower, upper, _ = v29_exact()
    assert a.numerical_k is not None and a.margin_lower_k is not None
    actual = max(abs(a.margin_lower_k - lower), abs((a.margin_upper_k or 0.0) - upper))
    assert actual <= a.numerical_k < 3.1 * actual


def test_breaches_join_over_the_cycle_boundary() -> None:
    m, run, finer = v29_runs(5.0)
    a = assess(m, run, [limits(V29["lower"])], {}, finer=finer, startup_cycles=9)[0]
    _, _, ((_, up), _, (down, period)) = v29_exact()
    lengths = [end - start for start, end in a.breaches]
    assert len(lengths) == 4  # three cycles: both ends and two joined pairs
    assert lengths[1] == pytest.approx(up + period - down, abs=3.0)


# --- verdicts


@pytest.mark.parametrize(
    "lower,upper,allowance,verdict",
    [
        (290.0, 310.0, 1.0, "pass"),
        (299.0, 310.0, 1.0, "pass"),  # nothing left after the allowance is still inside
        (299.5, 310.0, 1.0, "fail with allowance"),
        (290.0, 300.5, 1.0, "fail with allowance"),
        (300.0, None, 0.0, "pass"),  # limits are inclusive
        (None, 300.0, 0.0, "pass"),
        (300.1, None, 0.0, "fail"),
        (None, 299.9, 5.0, "fail"),
        (None, None, 1.0, "not assessed"),
        (290.0, 310.0, None, "not assessed"),
        (None, 299.9, None, "fail"),  # a failure needs no allowance
    ],
)
def test_verdicts(lower, upper, allowance, verdict) -> None:
    m, run, finer = constant()
    given = {} if allowance is None else {"T-1": Allowance(allowance, "test")}
    a = assess(m, run, [limits(lower, upper)], given, finer=finer)[0]
    assert a.verdict == verdict
    assert bool(a.breaches) == (verdict == "fail")
    if verdict == "fail":
        assert a.breaches == ((0.0, 20.0),)


def test_no_pass_without_a_finer_run() -> None:
    m, run, _ = constant()
    a = assess(m, run, [limits(290.0, 310.0)], ONE)[0]
    assert a.verdict == "unresolved" and "finer" in a.reason


def test_a_coarse_run_cannot_pass_by_less_than_its_error() -> None:
    m, run, finer = v29_runs(20.0)
    _, upper, _ = v29_exact()
    peak = V29["upper"] - upper
    for room, verdict in ((0.2, "unresolved"), (5.0, "pass")):
        r = limits(None, peak + room)
        a = assess(m, run, [r], {"T-1": Allowance(0.0, "test")}, finer=finer, startup_cycles=11)[0]
        assert a.verdict == verdict


def slow(repeats: int) -> tuple[Model, MissionResult, MissionResult]:
    """tau = 10 cycles, warming from 280 towards 380 K."""
    m = Model()
    m.add_node("part", 1000.0, 280.0, q=10.0)
    m.add_boundary("sink", 280.0)
    m.add_conductor("part", "sink", 0.1)
    case = MissionCase(1000.0, (MissionMode(0.0, "on"),), repeats=repeats)
    return m, solve_mission(m, case, 50.0), solve_mission(m, case, 25.0)


def test_an_unsettled_run_cannot_pass_for_repeated_operation() -> None:
    """After five cycles the node is 39 K above its start and 61 K below its end."""
    m, run, finer = slow(5)
    r = [limits(None, 350.0)]
    a = assess(m, run, r, ONE, finer=finer, startup_cycles=4)[0]
    assert a.margin_k is not None and a.margin_k > 29
    assert a.verdict == "unresolved" and a.numerical_k > 60
    close = assess(m, run, [limits(None, 319.0)], ONE, finer=finer, startup_cycles=4)[0]
    assert close.verdict == "fail" and "less than the numerical error" in close.reason
    alone = assess(m, run, r, ONE, finer=finer, periodic=False)[0]
    assert alone.verdict == "pass" and alone.numerical_k < 1


def test_v27b_a_radiating_box_is_farther_away_than_the_linear_estimate() -> None:
    computed, exact, linear = v27b_distance()
    assert computed == pytest.approx(exact, abs=V27B_TOL)
    assert linear < 36 < 44 < exact
    m, run, finer = v27b_runs()
    r = Requirement("BOX", "box", "test", 253.15)
    two = {"BOX": Allowance(2.0, "test")}
    a = assess(m, run, [r], two, finer=finer, startup_cycles=1)[0]
    assert a.lowest_k == pytest.approx(291.010, abs=1e-3)
    assert a.numerical_k == pytest.approx(44.064, abs=1e-3)
    assert a.verdict == "unresolved"  # it passed with the linear 35 K


def test_the_distance_is_that_of_the_farthest_node() -> None:
    """The panel follows the sunlight, the box behind it is still 66 K too warm."""
    m = Model()
    m.add_node("panel", 100.0, 300.0)
    m.add_node("box", 20000.0, 330.0)
    m.add_boundary("space", 3.0)
    m.add_boundary("carrier", 240.0)
    m.add_conductor("panel", "box", 0.1)
    m.add_conductor("box", "carrier", 0.1)
    m.add_radiative_link("panel", "space", 0.02)
    modes = (
        MissionMode(0.0, "sunlight", {"panel": 14.0}),
        MissionMode(1620.0, "eclipse", {"panel": 0.7}),
        MissionMode(3780.0, "sunlight", {"panel": 14.0}),
    )
    case = MissionCase(5400.0, modes, repeats=3)
    run, finer = (solve_mission(m, case, dt) for dt in (10.0, 5.0))
    r = Requirement("PANEL", "panel", "test", 236.0)
    given = {"PANEL": Allowance(0.0, "test")}
    a, alone = (
        assess(m, run, [r], given, finer=finer, startup_cycles=2, periodic=periodic)[0]
        for periodic in (True, False)
    )
    first = next(s.first for s in run.spans if s.cycle == 2)
    true = np.abs(solve_periodic(m, case, 10.0).T - run.T[first:]).max()
    assert true == pytest.approx(66.459, abs=1e-3)
    assert a.numerical_k - alone.numerical_k == pytest.approx(true, abs=1e-3)
    assert a.numerical_k == pytest.approx(67.181, abs=1e-3)
    assert a.lowest_k == pytest.approx(270.541, abs=1e-3) and a.verdict == "unresolved"


def test_a_distance_that_cannot_be_found_prevents_a_pass() -> None:
    """Far below its balance the box hardly radiates, and the iteration does not settle."""
    m, run, finer = v27b_runs(T0=90.0)
    r = Requirement("BOX", "box", "test", upper_k=253.15)
    a = assess(m, run, [r], {"BOX": Allowance(0.0, "test")}, finer=finer, startup_cycles=1)[0]
    assert a.numerical_k == math.inf and a.verdict == "unresolved"
    assert a.reason == "too few cycles to estimate the numerical error"


@pytest.mark.filterwarnings("ignore::thermal_network.InputWarning")
def test_a_plate_at_rest_at_0_k_has_settled() -> None:
    m, *_ = constant()
    m.add_node("plate", 10.0, 0.0)
    m.add_boundary("space", 0.0)
    m.add_radiative_link("plate", "space", 0.01)
    case = MissionCase(10.0, (MissionMode(0.0, "on"),), repeats=2)
    run, finer = (solve_mission(m, case, dt) for dt in (1.0, 0.5))
    a = assess(m, run, [limits(290.0, 310.0)], ONE, finer=finer)[0]
    assert a.verdict == "pass" and a.numerical_k < 1e-9


# --- modes, start-up and switch-on


def test_limits_hold_only_in_their_modes() -> None:
    """300 K at the start, 320 K at 10 s, back at 20 s, 280 K at 30 s."""
    modes = (MissionMode(0.0, "warm"), MissionMode(16.0, "cold"), MissionMode(24.0, "warm"))
    m, run, finer = ramp([(0, 300), (10, 320), (20, 300), (30, 270)], modes)
    warm, cold, both, on, other = (
        assess(m, run, [limits(285.0, 310.0, **kw)], ONE, finer=finer, periodic=False)[0]
        for kw in (
            {"modes": ("warm",)},
            {"modes": ("cold",)},
            {},
            {"modes": ("warm",), "at_start": True},
            {"modes": ("safe",)},
        )
    )
    np.testing.assert_allclose(warm.breaches, [(5, 15), (25, 30)], atol=1e-9)
    assert (warm.lowest_k, warm.highest_k) == pytest.approx((270.0, 320.0))
    assert warm.worst_at_s == 30.0
    assert not cold.breaches and cold.margin_k == pytest.approx(2.0)
    assert cold.verdict == "pass"
    assert both.breaches == warm.breaches
    # switch-on at 0 s (300 K) and at 24 s (288 K)
    assert (on.lowest_k, on.highest_k) == pytest.approx((288.0, 300.0)) and on.verdict == "pass"
    assert other.verdict == "not applicable" and "safe" in other.reason


def test_a_switch_on_below_its_limit_is_a_breach_without_duration() -> None:
    modes = (MissionMode(0.0, "off"), MissionMode(24.0, "on"))
    m, run, finer = ramp([(0, 300), (30, 270)], modes, repeats=1)
    r = limits(280.0, modes=("on",), at_start=True)
    a = assess(m, run, [r], ONE, finer=finer, periodic=False)[0]
    assert a.lowest_k == pytest.approx(276.0) and a.verdict == "fail"
    assert a.breaches == ((24.0, 24.0),) and a.breach_s == 0.0


def test_a_mode_that_goes_on_in_the_next_cycle_does_not_start_again() -> None:
    m, run, finer = constant()
    r = limits(290.0, modes=("on",), at_start=True)
    kw = {"finer": finer, "startup_cycles": 1}
    assert assess(m, run, [r], ONE, **kw)[0].verdict == "not applicable"
    assert assess(m, run, [r], ONE, finer=finer)[0].verdict == "not applicable"
    assert assess(m, run, [r], ONE, finer=finer, periodic=False)[0].verdict == "pass"


def test_a_mode_over_the_end_of_a_periodic_cycle_starts_once() -> None:
    """A radio that transmits from 5000 s of one cycle to 1200 s of the next is hot at 0 s."""
    m = Model()
    m.add_node("part", 200.0, 290.0)
    m.add_boundary("frame", 290.0)
    m.add_conductor("part", "frame", 0.2)
    on = {"part": 8.0}
    modes = (
        MissionMode(0.0, "downlink", on),
        MissionMode(1200.0, "idle"),
        MissionMode(5000.0, "downlink", on),
    )
    run, finer = (solve_periodic(m, MissionCase(6000.0, modes), dt) for dt in (5.0, 2.5))
    r = [limits(None, 300.0, modes=("downlink",), at_start=True)]
    a, alone = (
        assess(m, run, r, ONE, finer=finer, periodic=periodic)[0] for periodic in (True, False)
    )
    assert a.highest_k == pytest.approx(290.805, abs=1e-3) and a.verdict == "pass"
    assert alone.highest_k == pytest.approx(315.545, abs=1e-3) and alone.verdict == "fail"
    assert a.numerical_k == pytest.approx(0.100, abs=1e-3)
    assert alone.numerical_k == pytest.approx(0.100, abs=1e-3)


def test_startup_cycles_are_left_out() -> None:
    m, run, finer = slow(40)
    r = [limits(330.0)]
    assert assess(m, run, r, ONE, finer=finer)[0].verdict == "fail"
    assert assess(m, run, r, ONE, finer=finer, startup_cycles=20)[0].verdict == "pass"
    with pytest.raises(ValueError, match="at least one of 40"):
        assess(m, run, r, ONE, finer=finer, startup_cycles=40)


# --- thermostats without a repeating pattern


def heated(repeats: int, *, slow_node: bool = False) -> tuple[Model, MissionResult, MissionResult]:
    """20 s readings on a 990 s cycle: the switching drifts through the cycle."""
    m = Model()
    m.add_node("part", 100.0, 291.0)
    m.add_boundary("sink", 260.0)
    m.add_conductor("part", "sink", 0.1)
    if slow_node:  # tau = 20 cycles, warming towards 380 K
        m.add_node("slow", 19800.0, 280.0, q=100.0)
        m.add_boundary("mount", 280.0)
        m.add_conductor("slow", "mount", 1.0)
    h = Heater("h", "part", "part", 5.0, 290.0, 292.0, sample_s=20.0)
    case = MissionCase(990.0, (MissionMode(0.0, "on"),), repeats=repeats)
    return m, solve_mission(m, case, 10.0, None, [h]), solve_mission(m, case, 5.0, None, [h])


def test_two_halves_stand_in_for_a_periodic_thermostat() -> None:
    m, run, finer = heated(12)
    r = [limits(285.0, 295.0)]
    zero = {"T-1": Allowance(0.0, "test")}
    a = assess(m, run, r, zero, finer=finer, startup_cycles=2)[0]
    assert a.verdict == "pass" and 0 < a.numerical_k < 1.0
    tight = [limits(a.lowest_k - 0.5 * a.numerical_k, 295.0)]
    assert assess(m, run, tight, zero, finer=finer, startup_cycles=2)[0].verdict == "unresolved"
    single = assess(m, run, r, zero, finer=finer, startup_cycles=11)[0]
    assert single.verdict == "unresolved" and single.numerical_k == math.inf


def test_a_slow_drift_next_to_a_thermostat_is_not_overlooked() -> None:
    """Halves of four cycles differ by less than what is still to come."""
    m, run, finer = heated(10, slow_node=True)
    r = Requirement("S", "slow", "test", None, 375.0)
    a = assess(m, run, [r], {"S": Allowance(0.0, "t")}, finer=finer, startup_cycles=2)[0]
    still = 380.0 - a.highest_k
    assert a.margin_k > 0 and a.verdict == "unresolved"
    assert 0.95 * still < a.numerical_k < 1.5 * still


@cache
def battery(period: float, cycles: int) -> tuple[Model, MissionResult, MissionResult]:
    """The heater of the README and a payload that starts at 2000 s, after two more cycles."""
    m = Model()
    m.add_node("part", 250.0, 276.0)
    m.add_boundary("structure", 250.0)
    m.add_conductor("part", "structure", 0.05)
    h = Heater("h", "part", "part", 3.0, 275.0, 278.0, sample_s=60.0)
    modes = (
        MissionMode(0.0, "idle"),
        MissionMode(2000.0, "payload", {"part": 0.3}),
        MissionMode(2600.0, "idle"),
    )
    case = MissionCase(period, modes, repeats=2 + cycles)
    return m, solve_mission(m, case, 20.0, None, [h]), solve_mission(m, case, 10.0, None, [h])


PAYLOAD = {"modes": ("payload",)}
SWITCH_ON = {"modes": ("payload",), "at_start": True}


def test_the_numerical_error_comes_from_where_the_limit_holds() -> None:
    """Half the step moves the switching. The payload then starts 1.4 K colder."""
    m, run, finer = battery(5740.0, 2)
    r = [limits(276.0, **SWITCH_ON)]
    kw = {"startup_cycles": 2, "periodic": False}
    a = assess(m, run, r, ZERO, finer=finer, **kw)[0]
    assert a.lowest_k == pytest.approx(276.412, abs=1e-3)
    assert a.numerical_k == pytest.approx(8.256, abs=1e-3)
    assert a.verdict == "unresolved"
    whole = assess(m, run, [limits(270.0)], ZERO, finer=finer, **kw)[0]
    assert whole.numerical_k == pytest.approx(0.0785, abs=1e-4)  # 0.013 K between the runs
    fine = assess(m, finer, r, ZERO, **kw)[0]
    assert fine.lowest_k == pytest.approx(275.036, abs=1e-3) and fine.verdict == "fail"


@pytest.mark.parametrize(
    "cycles,lower,where,lowest,numerical,verdict",
    [
        (2, 276.0, SWITCH_ON, 277.403, math.inf, "unresolved"),
        (31, 276.0, SWITCH_ON, 274.991, math.inf, "fail"),
        (32, 276.0, SWITCH_ON, 274.991, 0.3453, "fail"),
        (31, 270.0, PAYLOAD, 274.869, math.inf, "unresolved"),
        (32, 270.0, PAYLOAD, 274.869, 0.0183, "pass"),
        (2, 270.0, {}, 274.704, 0.1543, "pass"),
        (32, 270.0, {}, 274.704, 0.0183, "pass"),
    ],
)
def test_limits_that_hold_for_a_part_of_the_time_need_more_cycles(
    cycles, lower, where, lowest, numerical, verdict
) -> None:
    """The thermostat drifts through the cycle and meets the payload differently each time."""
    m, run, finer = battery(5560.0, cycles)
    a = assess(m, run, [limits(lower, **where)], ZERO, finer=finer, startup_cycles=2)[0]
    assert a.lowest_k == pytest.approx(lowest, abs=1e-3)
    assert a.numerical_k == pytest.approx(numerical, abs=1e-4)
    assert a.verdict == verdict
    if verdict == "unresolved":
        assert a.reason == "too few cycles to estimate the numerical error"


def test_a_node_without_a_path_next_to_a_thermostat_is_rejected() -> None:
    m, *_ = heated(3)
    m.add_node("loose", 100.0, 300.0)
    h = Heater("h", "part", "part", 5.0, 290.0, 292.0, sample_s=20.0)
    case = MissionCase(990.0, (MissionMode(0.0, "on"),), repeats=3)
    run, finer = (solve_mission(m, case, dt, None, [h]) for dt in (10.0, 5.0))
    r = [Requirement("T-1", "loose", "test", 270.0)]
    with pytest.raises(ValueError, match="'loose' have no conductive or radiative path"):
        assess(m, run, r, ZERO, finer=finer)
    assert assess(m, run, r, ZERO, finer=finer, periodic=False)[0].verdict == "pass"


@pytest.mark.filterwarnings("ignore::thermal_network.InputWarning")
def test_a_drift_that_does_not_decay_prevents_a_pass() -> None:
    """A radiating plate at rest at 0 K has no conductance, so nothing bounds its drift."""
    m, *_ = heated(3)
    m.add_node("plate", 10.0, 0.0)
    m.add_boundary("space", 0.0)
    m.add_radiative_link("plate", "space", 0.01)
    h = Heater("h", "part", "part", 5.0, 290.0, 292.0, sample_s=20.0)
    case = MissionCase(990.0, (MissionMode(0.0, "on"),), repeats=3)
    run, finer = (solve_mission(m, case, dt, None, [h]) for dt in (10.0, 5.0))
    r = [Requirement("T-1", "plate", "test", upper_k=100.0)]
    a = assess(m, run, r, ZERO, finer=finer)[0]
    assert a.numerical_k == math.inf and a.verdict == "unresolved"


# --- the finer run has to be one


def test_a_run_that_is_not_finer_is_rejected() -> None:
    m, run, finer = constant()
    with pytest.raises(ValueError, match="divide every step"):
        assess(m, run, [limits(290.0)], ONE, finer=run)
    with pytest.raises(ValueError, match="divide every step"):
        assess(m, finer, [limits(290.0)], ONE, finer=run)
    warmer = constant(301.0)[2]
    with pytest.raises(ValueError, match="another case"):
        assess(m, run, [limits(290.0)], ONE, finer=warmer)


def test_a_pulse_shorter_than_both_steps_is_noticed() -> None:
    """Half the step changes nothing inside the pulse, so its error would stay hidden."""
    m = Model()
    m.add_node("part", 2.0, 280.0)
    m.add_boundary("sink", 280.0)
    m.add_conductor("part", "sink", 1.0)
    modes = (
        MissionMode(0.0, "off"),
        MissionMode(2.0, "on", {"part": 8.0}),
        MissionMode(2.25, "off"),
    )
    case = MissionCase(6.0, modes)
    run, half, fine = (solve_mission(m, case, dt) for dt in (1.0, 0.5, 0.125))
    r = [limits(None, 290.0)]
    with pytest.raises(ValueError, match="between events"):
        assess(m, run, r, ONE, finer=half, periodic=False)
    a = assess(m, run, r, ONE, finer=fine, periodic=False)[0]
    exact = 280.0 + 8.0 * (1.0 - math.exp(-0.25 / 2.0))
    assert abs(a.highest_k - exact) <= a.numerical_k


# --- several cases


def result(verdict: str, margin: float, modes: tuple[str, ...] = ("hot",)) -> Assessment:
    r = limits(280.0, modes=("hot", "cold"))
    given = Allowance(0.0, "test")
    return Assessment(
        r, verdict, verdict, 280 + margin, 300.0, margin, None, 0.0, (), given, 0.0,
        frozenset(modes),
    )  # fmt: skip


def test_the_governing_case_decides() -> None:
    r = result("pass", 5.0).requirement
    hot, cold = result("pass", 5.0), result("pass", 3.0, ("cold",))
    assert governing_case(r, {"h": hot, "c": cold}) == ("c", cold)
    failed = result("fail", -1.0, ("cold",))
    assert governing_case(r, {"h": hot, "c": failed}) == ("c", failed)
    # a failure stands even if another case is missing
    assert governing_case(r, {"x": None, "c": failed}) == ("c", failed)


def test_an_unresolved_case_governs_over_a_pass_with_less_margin() -> None:
    passed, unresolved = result("pass", 3.0), result("unresolved", 9.0, ("cold",))
    cases = {"p": passed, "u": unresolved}
    assert governing_case(passed.requirement, cases) == ("u", unresolved)


def test_the_margin_left_after_the_allowance_decides_between_equal_verdicts() -> None:
    plain = result("pass", 5.0)
    uncertain = replace(result("pass", 6.0, ("cold",)), allowance=Allowance(4.0, "test"))
    cases = {"plain": plain, "uncertain": uncertain}
    assert governing_case(plain.requirement, cases) == ("uncertain", uncertain)


def test_a_missing_case_or_mode_prevents_a_pass() -> None:
    r = result("pass", 5.0).requirement
    hot, cold = result("pass", 5.0), result("pass", 3.0, ("cold",))
    name, a = governing_case(r, {"h": hot, "c": cold, "end face": None})
    assert name == "c" and a.verdict == "not assessed" and "end face" in a.reason
    assert a.margin_k == 3.0
    name, a = governing_case(r, {"h": hot})
    assert a.verdict == "not assessed" and "'cold' was not run" in a.reason
    name, a = governing_case(r, {"h": None})
    assert name is None and a.verdict == "not assessed"
    idle = replace(result("not applicable", 0.0, ()), margin_lower_k=None)
    assert governing_case(r, {"h": idle})[1].verdict == "not assessed"
    with pytest.raises(ValueError, match="another requirement"):
        governing_case(limits(300.0), {"h": hot})
    with pytest.raises(ValueError, match="at least one"):
        governing_case(r, {})


# --- inputs


@pytest.mark.parametrize(
    "change,message",
    [
        ({"id": " "}, "id"),
        ({"source": ""}, "source"),
        ({"lower_k": math.nan}, "finite"),
        ({"lower_k": -20.0}, "below 0 K"),  # degrees Celsius by mistake
        ({"lower_k": 310.0, "upper_k": 300.0}, "below the upper"),
        ({"modes": "hot"}, "tuple"),
    ],
)
def test_bad_requirements(change: dict, message: str) -> None:
    good = {"id": "T-1", "node": "part", "source": "test", "lower_k": 280.0}
    with pytest.raises(ValueError, match=message):
        Requirement(**(good | change))


def test_bad_allowances_and_names() -> None:
    for kelvin, source in ((-1.0, "test"), (math.inf, "test"), (5.0, " ")):
        with pytest.raises(ValueError):
            Allowance(kelvin, source)
    m, run, _ = constant()
    with pytest.raises(ValueError, match="'sink' in 'S' is not a diffusion node"):
        assess(m, run, [Requirement("S", "sink", "test", 200.0)], {})
    with pytest.raises(ValueError, match="'typo'"):
        assess(m, run, [limits(300.0)], {"typo": Allowance(1.0, "test")})
    with pytest.raises(ValueError, match="unique"):
        assess(m, run, [limits(300.0), limits(310.0)], {})
