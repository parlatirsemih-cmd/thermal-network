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


def test_every_node_of_the_network_has_both_operating_limits() -> None:
    rs = [r for part in study.SETTING for r in study.requirements(part)]
    assert {r.id for r in rs} >= {f"{side} {n}" for side in ("MAX", "MIN") for n in boards.NODES}
    assert {r.id for r in rs if r.lower_k is r.upper_k is None} == {
        f"SURVIVAL {n}" for n in (*boards.UNITS, "battery")
    }


def test_the_orbits_use_the_averaging_time_of_their_part() -> None:
    orbit = CircularOrbit(cube.value("altitude"), 0.0)
    builder = partial(boards.build, power=study.HOT.power)
    units = cases.units("nadir", 0.0)
    local, _ = cube.time_constants(orbit, units, nodes=boards.NODES, builder=builder)
    for part, orbits in study.SETTING.items():
        for node in cases.PARTS[part]:
            assert {averaging_time(local[node])} == {key[0] for _, _, key in orbits}


@pytest.mark.parametrize("part", study.SETTING)
@pytest.mark.parametrize("i", range(3))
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
    near = [beta - 1.0, beta + 1.0]
    if attitude in cases.BOTH_SIGNS:
        near.append(-beta)
    others += [(averaging, environment, b) for b in near]
    assert extreme(key) > max(map(extreme, others)) - 0.02


def test_battery_verdicts() -> None:
    """Too hot and too cold. A missing survival limit stays visible."""
    results = {own.requirement.id: (name, own, all_) for name, own, all_ in
               study.assess_part("battery", steps=90)}  # fmt: skip
    name, own, overall = results["MAX battery"]
    assert name == "hot transmit, long edge to Sun" and own.verdict == overall.verdict == "fail"
    assert own.margin_k == pytest.approx(-9.8, abs=0.1)
    name, own, overall = results["MIN battery"]
    assert name == "cold operating, nadir" and own.verdict == overall.verdict == "fail"
    assert own.margin_k == pytest.approx(-18.5, abs=0.2)
    assert own.breach_s == pytest.approx(CircularOrbit(400e3, 0.0).period)  # all orbit long
    _, own, _ = results["SURVIVAL battery"]
    assert own.verdict == "not assessed" and own.reason == "no limit given"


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
    orbit = (study.HOT, "+x end to Sun", (1800.0, "hot_olr", 70.218))
    found = study.check(orbit, study.requirements("battery"))
    assert set(found.values()) == {None}
