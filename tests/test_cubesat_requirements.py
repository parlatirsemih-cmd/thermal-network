"""Checks of the 3U requirements example (examples/cubesat_requirements.py, D-043)."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402
import cubesat_boards as boards  # noqa: E402
import cubesat_cases as cases  # noqa: E402
import cubesat_requirements as study  # noqa: E402

from thermal_network import CircularOrbit, averaging_time  # noqa: E402


def test_every_node_has_both_operating_limits_and_a_survival_entry() -> None:
    rs = {r.id: r for part in study.SETTING for r in study.requirements(part)}
    for n in boards.NODES:
        assert rs[f"MAX {n}"].upper_k is not None and rs[f"MIN {n}"].lower_k is not None
        assert rs[f"MAX {n}"].modes == ("hot operating", "hot transmit", "cold operating")
    unknown = {r.id for r in rs.values() if r.lower_k is r.upper_k is None}
    known = ("battery", "payload")
    assert unknown == {f"SURVIVAL {n}" for n in boards.NODES if n not in known}
    assert rs["SURVIVAL MIN battery"].lower_k == pytest.approx(273.15 - 20)
    assert rs["SURVIVAL MIN battery"].modes == ("hot survival", "cold survival")


def test_the_orbits_use_the_averaging_time_of_their_part() -> None:
    orbit = CircularOrbit(cube.value("altitude"), 0.0)
    builder = partial(boards.build, power=study.HOT.power)
    units = cases.units("nadir", 0.0)
    local, _ = cube.time_constants(orbit, units, nodes=boards.NODES, builder=builder)
    for part, orbits in study.SETTING.items():
        for node in cases.PARTS[part]:
            assert {averaging_time(local[node])} == {key[0] for _, _, key in orbits}


@pytest.mark.parametrize(
    "part,i", [(part, i) for part, orbits in study.SETTING.items() for i in range(len(orbits))]
)
def test_the_orbits_set_the_envelope(part: str, i: int) -> None:
    """No other environment, 1 degree more or less in beta or -beta is more extreme."""
    mode, attitude, key = study.SETTING[part][i]
    averaging, environment, beta = key

    def extreme(key: cases.Key) -> float:
        run = cases.solve(mode, attitude, key, steps=90)
        assert run is not None
        T = [cases.temperature(run, node, mode.hot) for node in cases.PARTS[part]]
        return max(T) if mode.hot else -min(T)

    others = [(averaging, name, beta) for name in mode.cases if name != environment]
    near = [beta - 1.0 if beta < 0 else abs(beta - 1.0), beta + 1.0]
    if attitude in cases.BOTH_SIGNS:
        near.append(-beta)
    others += [(averaging, environment, b) for b in near]
    assert extreme(key) > max(map(extreme, others)) - 0.02


def test_battery_verdicts() -> None:
    """Too cold, too hot with the allowance only, and far too cold in survival mode."""
    results = {a.requirement.id: (name, a) for name, a in study.assess_part("battery", steps=90)}
    name, a = results["MAX battery"]
    assert name == "hot transmit, nadir" and a.verdict == "fail with allowance"
    assert a.margin_k == pytest.approx(0.2, abs=0.1)
    name, a = results["MIN battery"]
    assert name == "cold operating, nadir" and a.verdict == "fail"
    assert a.margin_k == pytest.approx(-16.4, abs=0.2)
    assert a.breach_s == pytest.approx(CircularOrbit(400e3, 0.0).period)  # all orbit long
    name, a = results["SURVIVAL MIN battery"]
    assert name == "cold survival, +x end to Sun" and a.margin_k == pytest.approx(-33.9, abs=0.2)
    assert results["SURVIVAL MAX battery"][1].verdict == "pass"


def test_an_unknown_limit_stays_visible() -> None:
    results = {a.requirement.id: a for _, a in study.assess_part("obc", steps=90)}
    a = results["SURVIVAL obc"]
    assert a.verdict == "not assessed" and a.reason == "no limit given"


def test_the_mission_run_is_the_run_of_the_case_list() -> None:
    orbit = study.SETTING["battery"][1]
    found = study.check(orbit, study.requirements("battery"), steps=90)["MAX battery"]
    run = cases.solve(*orbit, steps=90)
    assert found is not None and run is not None and found.highest_k is not None
    assert found.highest_k - 273.15 == pytest.approx(
        cases.temperature(run, "battery", True), abs=2e-3
    )
    assert found.numerical_k is not None and 0 < found.numerical_k < 1.0


def test_an_orbit_without_enough_power_gives_no_result() -> None:
    orbit = (study.HOT, "+x end to Sun", (1800.0, "hot_olr", 0.0))
    found = study.check(orbit, study.requirements("battery"))
    assert set(found.values()) == {None}
