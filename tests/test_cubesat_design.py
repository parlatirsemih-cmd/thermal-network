"""Checks of the 3U design study (examples/cubesat_design.py, D-047)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402
import cubesat_boards as boards  # noqa: E402
import cubesat_cases as cases  # noqa: E402
import cubesat_design as study  # noqa: E402
import cubesat_requirements as limits  # noqa: E402
import cubesat_uncertainty as uncertainty  # noqa: E402
from cubesat_3u_data import value  # noqa: E402

COLD_ORBIT = (study.COLD, "nadir", (1800.0, "cold_olr", 0.0))
HOT_ORBIT = (study.HOT, "nadir", (1800.0, "hot_olr", 70.218))


def test_the_default_design_is_the_baseline_network() -> None:
    params = boards.Design().inputs()
    assert boards.conductors(params) == boards.conductors()
    assert boards.radiation(params) == boards.radiation()
    assert boards.capacitances(params) == boards.capacitances()
    assert params == replace(boards.DEFAULTS, G_payload=boards.DEFAULTS.G_mount)


def test_changes_of_the_selected_design_reach_the_network() -> None:
    p = study.SELECTED.inputs()
    assert p.cell_alpha == pytest.approx(0.75 * 0.86 + 0.25 * 0.08)
    assert p.cell_eps == pytest.approx(0.75 * 0.82 + 0.25 * 0.81)
    assert (p.end_alpha, p.end_eps) == (0.90, 0.86)
    model = boards.build(dict.fromkeys(boards.NODES, 280.0), params=p, power=study.HOT.power)
    G = {(g.a, g.b): g.G for g in model.conductors}
    assert G["-x", "payload"] == pytest.approx(0.1)
    assert G["+x", "magnetorquer"] == pytest.approx(value("G_stack_end_face"))
    C = {n.name: n.capacitance for n in model.nodes}
    plain = cube.capacitances()
    assert C["+y"] == pytest.approx(2.5 * plain["+y"]) and C["+x"] == pytest.approx(plain["+x"])

    def sees_panels(params: boards.Inputs) -> float:
        links = boards.radiation(params)
        return sum(R for a, b, R in links if "payload" in (a, b) and "battery" not in (a, b))

    # foil of 0.03 instead of 0.86: the exchange falls almost in proportion
    assert sees_panels(p) < 0.05 * sees_panels(boards.DEFAULTS)


def test_strap_and_battery_foil() -> None:
    links = boards.conductors(replace(boards.BASELINE, G_strap=0.3).inputs())
    strap = [G for a, b, G in links if a == "transceiver" and b in cube.LONG]
    assert strap == pytest.approx([0.075] * 4)
    foil = replace(boards.BASELINE, battery_foil=True).inputs().R_battery
    pair = 1 / (1 / 0.03 + 1 / 0.90 - 1)
    assert foil == pytest.approx(cube.battery_exchange_area() / 0.75 * pair)


@pytest.mark.parametrize("design", [*study.SINGLE, *study.STEPS], ids=lambda d: d.name)
def test_nominal_ranges_give_the_design_itself(design: boards.Design) -> None:
    """A range around another coating would silently undo the change."""
    assert design.inputs(study.nominal(design)) == design.inputs()


def test_ranges_follow_the_coatings_and_stay_physical() -> None:
    ranges = uncertainty.inputs_of(study.SELECTED)
    assert ranges.keys() - uncertainty.INPUTS.keys() == {"rest_alpha", "rest_eps", "foil_eps"}
    assert ranges["end_alpha"].nominal == 0.90
    for name, p in ranges.items():
        low, high = p.nominal - p.half_width, p.nominal + p.half_width
        assert low > 0, name
        if name.endswith(("alpha", "eps")):
            assert high <= 1, name
            for x in (low, high):
                study.SELECTED.inputs({name: x})
    assert uncertainty.inputs_of(boards.BASELINE) == uncertainty.INPUTS


def test_demand_holds_every_unit_at_its_switch_on_temperature() -> None:
    heat = study.demand(study.SELECTED, steps=90)
    evaluate = uncertainty.response(COLD_ORBIT, steps=90, design=study.SELECTED, heat=heat)
    y = evaluate(study.nominal(study.SELECTED))
    for node, on in study.ON_BELOW.items():
        T = y[f"{node}_min_K"] - 273.15
        assert T == pytest.approx(on, abs=0.03) if heat[node] > 0 else T > on
    assert heat["battery"] > 0 and heat["payload"] > 0


def test_heaters_hold_their_band_within_the_duty_limit() -> None:
    found = limits.simulate(COLD_ORBIT, study.SELECTED, 90)
    assert found is not None
    model, run, _, draw = found
    first = next(s.first for s in run.spans if s.cycle == limits.STARTUP)
    for h in study.SELECTED.heaters:
        assert run.T[first:, model.index(h.node)].min() > h.on_below_k - 1.0
        assert draw[h.name] < study.MAX_DUTY * h.power_w
    # a thermostat needs about the power that a constant heater would need
    need = study.demand(study.SELECTED, steps=90)
    assert sum(draw.values()) == pytest.approx(sum(need.values()), rel=0.1)


def test_a_stuck_heater_with_its_cutoff_does_nothing_in_the_hot_case() -> None:
    battery = study.SELECTED.heaters[0]
    results = {}
    for label, h in (
        ("bare", replace(battery, fault="on", cutoff=None)),
        ("safe", replace(battery, fault="on")),
    ):
        found = limits.simulate(HOT_ORBIT, replace(study.SELECTED, heaters=(h,)), 90)
        assert found is not None
        model, run, _, draw = found
        results[label] = run.T[-1, model.index("battery")] - 273.15, draw[h.name]
    assert results["bare"][0] > 45 > results["safe"][0]
    assert results["safe"][1] == 0.0


def test_little_albedo_costs_power_not_temperature() -> None:
    """The coldest environment is not the one that leaves least power for heaters."""
    left, environment = study.power_left(study.SELECTED)
    assert left > 0 and environment == "cold_albedo"
    warm, cold = (
        cases.solve(study.COLD, "nadir", (1800.0, name, 0.0), 90, study.SELECTED)
        for name in (environment, "cold_olr")
    )
    assert warm is not None and cold is not None
    assert cases.temperature(warm, "battery", False) > cases.temperature(cold, "battery", False)


def test_the_selected_design_passes_where_the_baseline_fails() -> None:
    """The transceiver is too hot and too cold in the baseline."""

    def verdicts(design: boards.Design, setting: limits.Setting) -> set[str]:
        orbits = {"transceiver": setting["transceiver"][:3]}
        found = limits.assess_part("transceiver", 360, orbits, design)
        return {a.verdict for _, a in found if not a.requirement.id.startswith("SURVIVAL")}

    assert verdicts(boards.BASELINE, limits.SETTING) == {"fail"}
    assert verdicts(study.SELECTED, study.SETTING) == {"pass"}


@pytest.mark.parametrize(
    "part,i", [(part, i) for part, orbits in study.SETTING.items() for i in range(len(orbits))]
)
def test_the_orbits_set_the_envelope_of_the_selected_design(part: str, i: int) -> None:
    """Heaters off. No other environment and no step of 1 degree in beta is more extreme."""
    mode, attitude, key = study.SETTING[part][i]
    if attitude != "nadir":
        pytest.skip("not the coldest usable orbit once the heaters need power")
    averaging, environment, beta = key

    def extreme(key: cases.Key) -> float:
        run = cases.solve(mode, attitude, key, 90, study.SELECTED)
        assert run is not None
        T = [cases.temperature(run, node, mode.hot) for node in cases.PARTS[part]]
        return max(T) if mode.hot else -min(T)

    others = [(averaging, name, beta) for name in mode.cases if name != environment]
    others += [(averaging, environment, b) for b in (abs(beta - 1.0), beta + 1.0)]
    assert extreme(key) > max(map(extreme, others)) - 0.02
    times = cases.averaging_times(study.SELECTED)
    assert {times[node] for node in cases.PARTS[part]} == {averaging}
