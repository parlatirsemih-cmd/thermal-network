"""Checks of the 3U design study (examples/cubesat_design.py, D-047)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402
import cubesat_boards as boards  # noqa: E402
import cubesat_cases as cases  # noqa: E402
import cubesat_design as study  # noqa: E402
import cubesat_requirements as limits  # noqa: E402
import cubesat_uncertainty as uncertainty  # noqa: E402
from cubesat_3u_data import value  # noqa: E402

from thermal_network import (  # noqa: E402
    SIGMA,
    design_environments,
    hemispherical_emissivity,
)

COLD_ORBIT = (study.COLD, "nadir", (1800.0, "cold_olr", 0.0))
HOT_ORBIT = (study.HOT, "nadir", (1800.0, "hot_olr", 70.218))


def test_the_default_design_is_the_baseline_network() -> None:
    params = boards.Design().inputs()
    assert boards.conductors(params) == boards.conductors()
    assert boards.radiation(params) == boards.radiation()
    assert boards.capacitances(params) == boards.capacitances()
    assert params.G_payload == pytest.approx(boards.DEFAULTS.G_mount)
    assert replace(params, G_payload=None) == boards.DEFAULTS


def test_changes_of_the_selected_design_reach_the_network() -> None:
    p = study.SELECTED.inputs()
    long, end = 7 * 30.175 / 340, 2 * 30.175 / 100  # shares covered with cells
    assert p.cell_alpha == pytest.approx(long * 0.86 + (1 - long) * 0.08)
    cell, teflon, hard = map(hemispherical_emissivity, (0.82, 0.68, 0.86))  # D-052
    assert p.cell_eps == pytest.approx(long * cell + (1 - long) * teflon)
    assert p.end_alpha == pytest.approx(end * 0.86 + (1 - end) * 0.90)
    assert p.end_eps == pytest.approx(end * cell + (1 - end) * hard)
    model = boards.build(dict.fromkeys(boards.NODES, 280.0), params=p, power=study.HOT.power)
    G = {(g.a, g.b): g.G for g in model.conductors}
    assert G["-x", "payload"] == pytest.approx(1 / (1 / 0.3 + 1 / boards.standoffs(10e-3)))
    assert G["+x", "magnetorquer"] == pytest.approx(value("G_stack_end_face"))
    C = {n.name: n.capacitance for n in model.nodes}
    plain = cube.capacitances()
    assert C["+y"] == pytest.approx(2.5 * plain["+y"]) and C["+x"] == pytest.approx(plain["+x"])

    def sees_panels(params: boards.Inputs) -> float:
        links = boards.radiation(params)
        return sum(R for a, b, R in links if "payload" in (a, b) and "battery" not in (a, b))

    # foil of 0.04 instead of 0.81: the exchange falls almost in proportion
    assert sees_panels(p) < 0.05 * sees_panels(boards.DEFAULTS)


def test_strap_and_battery_foil() -> None:
    links = boards.conductors(replace(boards.BASELINE, G_strap=0.3).inputs())
    strap = [G for a, b, G in links if a == "transceiver" and b in cube.LONG]
    assert strap == pytest.approx([0.075] * 4)
    foil = replace(boards.BASELINE, battery_foil=True).inputs().R_battery
    pair = 1 / (1 / hemispherical_emissivity(0.03, metal=True) + 1 / 0.90 - 1)
    assert foil == pytest.approx(cube.battery_exchange_area() / 0.75 * pair)


def test_the_emissivity_of_the_boards_can_be_replaced() -> None:
    """Used by the report for a source that does not say which value it lists."""
    params = boards.BASELINE.inputs({"board_eps": 0.8})
    links = {(a, b): R for a, b, R in boards.radiation(params)}
    assert links["obc", "transceiver"] == pytest.approx(value("board_side") ** 2 / (2 / 0.8 - 1))
    with pytest.raises(ValueError, match="emittance"):
        boards.BASELINE.inputs({"board_eps": 0.0})


def test_the_battery_is_judged_in_both_environments() -> None:
    """The shorter average is the hotter one, the longer average the colder one (D-053)."""
    assert cases.averaging_times(study.SELECTED)["battery"] == (896.0, 1800.0)
    x, T = study.nominal(study.SELECTED), {}
    for mode, environment, beta, side in (
        (study.TRANSMIT, "hot_olr", 70.218, "max"),
        (study.COLD, "cold_olr", 0.0, "min"),
    ):
        for t in (896.0, 1800.0):
            orbit = (mode, "nadir", (t, environment, beta))
            run = uncertainty.response(orbit, steps=120, design=study.SELECTED)
            T[side, t] = run(x)[f"battery_{side}_K"]
    assert T["max", 896.0] - T["max", 1800.0] == pytest.approx(0.9, abs=0.2)
    assert T["min", 1800.0] < T["min", 896.0]


def test_cells_on_the_sides_cost_battery_margin_and_give_no_power_when_cold() -> None:
    """The option with four cells on +y and -y (D-053): no output is lost at beta = 0."""
    unit = cases.units("nadir", 0.0)
    env = design_environments(value("inclination"), cases.ORBIT_AVERAGE)["cold_albedo"]
    sun = {
        face: float(
            cube.LoadTable(
                unit.times,
                {face: unit.solar[face] + env.albedo * unit.albedo[face] + unit.sza[face]},
            ).mean(0.0, float(unit.times[-1]))[0]
        )
        for face in cube.FACES
    }
    sides = sun["+y"] + sun["-y"]
    assert sides < 0.1 * (sun["+z"] + sun["-z"])


def test_how_often_the_payload_rule_applies() -> None:
    """Against random planes and seasons, from the angle between two unit vectors."""
    rng = np.random.default_rng(817)
    sun, node = rng.uniform(0.0, 2.0 * np.pi, (2, 200_000))
    tilt, i = np.radians((value("obliquity"), value("inclination")))
    s = np.array([np.cos(sun), np.sin(sun) * np.cos(tilt), np.sin(sun) * np.sin(tilt)])
    pole = np.array(
        [np.sin(i) * np.sin(node), -np.sin(i) * np.cos(node), np.full_like(node, np.cos(i))]
    )
    beta = np.degrees(np.arcsin((s * pole).sum(axis=0)))
    share = float((np.abs(beta) > boards.HIGH_BETA).mean())
    assert study.time_above(boards.HIGH_BETA) == pytest.approx(share, abs=0.002)
    assert share == pytest.approx(0.062, abs=0.002)


def test_the_options_differ_as_named() -> None:
    before, *_, selected, four = study.OPTIONS
    assert before.inputs().G_payload == pytest.approx(0.1)
    assert before.inputs().cell_alpha == pytest.approx(0.75 * 0.86 + 0.25 * 0.08)
    assert selected == replace(study.SELECTED, heaters=())
    p = four.inputs()
    assert [p.outside(f)[2] for f in ("+y", "-y", "+z", "+x")] == pytest.approx(
        [boards.share(4, "+y"), boards.share(4, "+y"), study.CELLS, study.END_CELLS]
    )


def test_the_payload_may_run_in_one_block() -> None:
    """Half of every orbit without a break, in the hottest orbit (D-053)."""
    import cubesat_evidence as evidence

    block = evidence.hottest_battery_with_one_block() - 273.15
    assert block < value("limit_battery_max") - 8.5  # allowance of the hot battery
    orbit = (study.HOT, "nadir", (896.0, "hot_olr", 70.218))
    even = uncertainty.response(orbit, steps=180, design=study.SELECTED)
    T = even(study.nominal(study.SELECTED))["battery_max_K"] - 273.15
    assert 0.5 < block - T < 1.2


def test_losses_cost_little_power_but_heat_the_battery() -> None:
    """An efficiency of 0.8 instead of 1: 0.3 W in the cold, 8 K in the hot orbit (D-053)."""
    x, cold = study.nominal(study.SELECTED), study.cold_orbit("cold_albedo")
    orbit = (study.TRANSMIT, "nadir", (896.0, "hot_olr", 70.218))
    hot = uncertainty.response(orbit, steps=90, design=study.SELECTED)
    draw, T = (
        [f(x | {"path_efficiency": e}) for e in (1.0, 0.8)]
        for f in (
            lambda x: study.draw(study.SELECTED, x, cold),
            lambda x: hot(x)["battery_max_K"],
        )
    )
    assert draw[1] - draw[0] == pytest.approx(0.32, abs=0.03)
    assert T[1] - T[0] == pytest.approx(8.3, abs=0.2)


def test_an_end_at_the_sun_has_to_be_bridged_by_the_battery() -> None:
    """No cold environment gives enough power for the heaters, and no heater means no margin."""
    for end in ("+x end to Sun", "-x end to Sun"):
        for environment in study.SURVIVAL.cases:
            orbit = (study.SURVIVAL, end, (1800.0, environment, 0.0))
            key = (cases.ORBIT_AVERAGE, environment, 0.0)
            missing = study.draw(study.SELECTED, orbit=orbit) - cases.cell_output(
                end, key, study.SELECTED
            )
            assert 1.5 < missing < 4.0
            assert 10.0 < value("battery_energy") / missing < 30.0


@pytest.mark.parametrize(
    ("design", "end", "warmer"),
    [(study.SELECTED, 0.86, 2.2), (boards.BASELINE, 0.67, 2.9)],
    ids=["selected", "baseline"],
)
def test_one_node_explains_what_the_conversion_changes(
    design: boards.Design, end: float, warmer: float
) -> None:
    """Normal instead of hemispherical emissivities, D-052: the network against
    sigma T^4 = mean heat / sum(eps A) in the hot operating orbit."""
    orbit = study.SETTING["battery"][0]
    mode, attitude, (averaging, name, beta) = orbit
    env = design_environments(value("inclination"), averaging)[name]
    after = study.nominal(design)
    normal = {"cell_eps": 0.82, "end_eps": end, "rest_eps": 0.68, "inner_eps": 0.86}
    before = after | {k: x for k, x in (normal | {"foil_eps": 0.03}).items() if k in after}

    def one_node(x: uncertainty.Values) -> float:
        p = design.inputs(x)
        draw = sum(cases.power(mode, beta, design).values())
        table = cube.case_table(cases.units(attitude, beta), env, params=p, load_w=draw)
        heat = table.mean(table.t_start, table.t_end).sum() + draw
        area = sum(cube.area(f) * (p.end_eps if f in cube.END else p.cell_eps) for f in cube.FACES)
        return float((heat / (SIGMA * area)) ** 0.25)

    battery = uncertainty.response(orbit, steps=90, design=design)
    network = battery(after)["battery_max_K"] - battery(before)["battery_max_K"]
    assert network == pytest.approx(warmer, abs=0.1)
    assert one_node(after) - one_node(before) == pytest.approx(network, abs=0.15)


@pytest.mark.parametrize("design", [*study.SINGLE, *study.STEPS], ids=lambda d: d.name)
def test_nominal_ranges_give_the_design_itself(design: boards.Design) -> None:
    """A range around another coating would silently undo the change."""
    assert design.inputs(study.nominal(design)) == design.inputs()


def test_ranges_follow_the_coatings_and_stay_physical() -> None:
    ranges = uncertainty.inputs_of(study.SELECTED)
    new = {"rest_alpha", "rest_eps", "foil_eps", "standoff_resistance"}
    assert ranges.keys() - uncertainty.INPUTS.keys() == new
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
    spread = uncertainty.combined(study.shifts(study.SELECTED, environment), "draw")
    assert 0 < left - spread < 0.2  # D-053, enough over the ranges, but only just
    warm, cold = (
        cases.solve(study.COLD, "nadir", (1800.0, name, 0.0), 90, study.SELECTED)
        for name in (environment, "cold_olr")
    )
    assert warm is not None and cold is not None
    assert cases.temperature(warm, "battery", False) > cases.temperature(cold, "battery", False)


def test_the_selected_design_passes_where_the_baseline_fails() -> None:
    """The transceiver is too hot in the baseline, and too cold with the allowance."""

    def verdicts(design: boards.Design, setting: limits.Setting) -> set[str]:
        orbits = {"transceiver": setting["transceiver"][:3]}
        found = limits.assess_part("transceiver", 360, orbits, design)
        return {a.verdict for _, a in found if not a.requirement.id.startswith("SURVIVAL")}

    assert verdicts(boards.BASELINE, limits.SETTING) == {"fail", "fail with allowance"}
    assert verdicts(study.SELECTED, study.SETTING) == {"pass"}


@pytest.mark.parametrize(
    "part,i", [(part, i) for part, orbits in study.SETTING.items() for i in range(len(orbits))]
)
def test_the_orbits_set_the_envelope_of_the_selected_design(part: str, i: int) -> None:
    """Heaters off. No other environment and no step of 1 degree in beta is more extreme."""
    mode, attitude, key = study.SETTING[part][i]
    averaging, environment, beta = key

    def extreme(key: cases.Key) -> float:
        run = cases.solve(mode, attitude, key, 90, study.SELECTED)
        assert run is not None
        T = [cases.temperature(run, node, mode.hot) for node in cases.PARTS[part]]
        return max(T) if mode.hot else -min(T)

    others = [(averaging, name, beta) for name in mode.cases if name != environment]
    others += [(averaging, environment, b) for b in (beta - 1.0, beta + 1.0)]
    times = cases.averaging_times(study.SELECTED)
    others += [
        (t, environment, beta) for node in cases.PARTS[part] for t in times[node] if t != averaging
    ]
    assert extreme(key) > max(map(extreme, others)) - 0.02
    assert all(averaging in times[node] for node in cases.PARTS[part])
