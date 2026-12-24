"""Integration checks for the 3U uncertainty study (D-032, D-042)."""

import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402
import cubesat_boards as boards  # noqa: E402
import cubesat_cases as cases  # noqa: E402
import cubesat_uncertainty as study  # noqa: E402
from cubesat_interior import interior  # noqa: E402

from thermal_network import CircularOrbit, design_environments, orbital_loads  # noqa: E402

OTHER = {
    "cell_alpha": 0.84,
    "end_alpha": 0.41,
    "cell_eps": 0.80,
    "end_eps": 0.74,
    "inner_eps": 0.78,
    "edge_resistance": 1.25,
    "stack_resistance": 0.8,
    "battery_resistance": 1.4,
    "board_conductance": 0.05,
    "battery_view": 1.2,
    "stack_capacity": 0.9,
    "battery_capacity": 1.1,
    "stack_power": 1.05,
    "battery_power": 0.95,
    "path_efficiency": 0.75,
}


def test_every_input_reaches_the_model() -> None:
    """Off-nominal values on every input, compared with hand-built quantities."""
    assert OTHER.keys() == study.INPUTS.keys()
    params, d = boards.BASELINE.inputs(OTHER), cube.DEFAULTS
    model = boards.build(dict.fromkeys(boards.NODES, 280.0), params=params, power=study.HOT.power)
    C = {n.name: n.capacitance for n in model.nodes}
    assert C["battery"] == pytest.approx(1.1 * d.C_battery)
    assert sum(C[unit] for unit in boards.UNITS) == pytest.approx(0.9 * d.C_stack)
    G = {(g.a, g.b): g.G for g in model.conductors}
    assert G["battery", "payload"] == G["battery", "converter"] == pytest.approx(d.G_battery / 2.8)
    assert G["-x", "payload"] == G["+x", "magnetorquer"] == pytest.approx(d.G_mount / 0.8)
    pairs = tuple(zip(boards.UNITS, boards.UNITS[1:], strict=False))
    assert [G[pair] for pair in pairs] == [0.05] * 4
    # an edge: 1.25 times the contact resistance, unchanged plates
    before = {(a, b): g for a, b, g in cube.conductors()}
    for edge, contact in ((("+y", "+z"), "long"), (("-z", "+x"), "short")):
        added = 0.25 / cube.value(f"G_contact_{contact}_edge")
        assert 1 / G[edge] == pytest.approx(1 / before[edge] + added)
    R = {(r.a, r.b): r.R for r in model.radiative_links}
    assert R["battery", "payload"] == R["battery", "converter"] == pytest.approx(0.6 * d.R_battery)
    assert R["+y", "space"] == pytest.approx(0.80 * cube.area("+y"))
    assert R["-x", "space"] == pytest.approx(0.74 * cube.area("-x"))
    units = tuple((unit, cube.value(f"{unit}_length")) for unit in boards.UNITS)
    inner = interior(eps=0.78, units=units).links
    links = [(r.a, r.b, r.R) for r in model.radiative_links]
    assert set(inner) <= set(links)
    # greyer walls exchange less in total (single pairs may gain by reflection)
    assert sum(x for *_, x in inner) < sum(x for *_, x in interior(units=units).links)


@pytest.mark.parametrize("case", study.SETTING)
def test_optics_enter_the_loads(case: str) -> None:
    mode, attitude, (averaging, environment, beta) = study.SETTING[case]
    params = boards.BASELINE.inputs(OTHER)
    orbit = CircularOrbit(400e3, beta)
    env = design_environments(51.6, averaging)[environment]
    units = cases.units(attitude, beta)
    combined = cube.case_table(units, env, params=params, load_w=mode.load_w)
    electric = cube.electric_fraction(units, env, mode.load_w)
    surfaces = cube.outer_surfaces(params, electric)
    for s in surfaces:
        assert s.absorptivity == pytest.approx(0.84 - electric if s.node in cube.LONG else 0.41)
    direct = orbital_loads(
        orbit, surfaces, env, orbit.period, attitude=cases.ATTITUDES[attitude](orbit)
    )
    np.testing.assert_array_equal(combined.times, direct.times)
    rows = [combined.names.index(name) for name in direct.names]
    np.testing.assert_allclose(combined.values[rows], direct.values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("case", study.SETTING)
def test_the_nominal_run_is_the_run_of_the_case_list(case: str) -> None:
    mode, attitude, key = study.SETTING[case]
    run = cases.solve(mode, attitude, key, steps=90)
    assert run is not None
    ours = study.response(study.SETTING[case], steps=90)(study.NOMINAL)
    for j, name in enumerate(boards.NODES):
        assert ours[name + "_min_K"] == pytest.approx(run.T[:, j].min(), abs=1e-9)
        assert ours[name + "_max_K"] == pytest.approx(run.T[:, j].max(), abs=1e-9)


@pytest.mark.parametrize("case", study.SETTING)
def test_the_case_sits_at_an_extreme_in_beta(case: str) -> None:
    """A changed model can move the orbit that sets the envelope."""
    mode, attitude, (averaging, environment, beta) = study.SETTING[case]
    j = boards.NODES.index("battery")
    others = [beta + 1.0, abs(beta - 1.0)]
    if attitude in cases.BOTH_SIGNS:
        others = [beta + 1.0, beta - 1.0, -beta]
    T = []
    for b in (beta, *others):
        run = cases.solve(mode, attitude, (averaging, environment, b), steps=90)
        assert run is not None
        T.append(run.T[:, j].max() if mode.hot else -run.T[:, j].min())
    assert T[0] > max(T[1:]) - 0.02


def test_a_power_range_changes_heat_and_electricity_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cells deliver what the boards dissipate, also away from nominal."""
    seen = {}
    real = cube.case_table

    def spy(u, env, *, params, load_w):
        seen["delivered"] = load_w
        return real(u, env, params=params, load_w=load_w)

    def stop(table, period, steps, *, nodes, builder):
        seen["used"] = builder(dict.fromkeys(nodes, 280.0)).loads().sum()
        raise RuntimeError("enough")

    monkeypatch.setattr(cube, "case_table", spy)
    monkeypatch.setattr(cube, "periodic_run", stop)
    with pytest.raises(RuntimeError, match="enough"):
        study.response(study.SETTING["cold operating"], steps=90)(
            study.NOMINAL | {"stack_power": 1.1}
        )
    battery = study.COLD.loads["battery"]
    # with the losses on the way from the cells
    assert seen["used"] == pytest.approx((1.1 * (2.25 - battery) + battery) / 0.8)
    assert seen["delivered"] == pytest.approx(seen["used"])


@pytest.mark.parametrize(
    "k,v",
    [
        ("cell_alpha", 0.24),
        ("cell_alpha", 1.01),
        ("end_alpha", -0.01),
        ("cell_eps", 0),
        ("inner_eps", np.nan),
        ("G_battery", np.inf),
        ("G_mount", -1),
        ("R_battery", 0),
        ("C_battery", 0),
        ("edge_joints", np.nan),
    ],
)
def test_bad_physical_inputs(k: str, v: float) -> None:
    with pytest.raises(ValueError):
        cube.ThermalInputs(**{k: v})


def test_ranges_must_stay_physical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = study.INPUTS["battery_view"]
    monkeypatch.setitem(study.INPUTS, "battery_view", replace(p, half_width=1.0))
    with pytest.raises(ValueError, match="positive"):
        study.save_settings(tmp_path, 8, 2, 90)


def test_range_shifts_use_both_ends_and_combine_as_a_root_sum_of_squares() -> None:
    """1/x reacts more at the low end: 2 against 1/1.5 for a factor of 1 +- 0.5."""

    def model(x: study.Values) -> study.Values:
        return {"T": 3.0 / x["battery_resistance"] + 40.0 * x["cell_alpha"]}

    shifts = study.range_shifts(model, model(study.NOMINAL))
    assert shifts["battery_resistance"][0]["T"] == pytest.approx(3.0)
    assert shifts["battery_resistance"][1]["T"] == pytest.approx(-1.0)
    assert shifts["cell_alpha"][0]["T"] == pytest.approx(-4.0)
    assert shifts["cell_alpha"][1]["T"] == pytest.approx(4.0)
    assert study.combined(shifts, "T") == pytest.approx(math.hypot(3.0, 4.0))


def test_study_pairing_and_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    offset = {"hot transmit": 40.0, "cold operating": 0.0, "cold survival": -30.0}

    def cheap(orbit, *, steps, ray_seed=study.RAY_SEED):
        def run(x):
            return {
                f"{name}_{side}_K": 280
                + x["battery_resistance"]
                + offset[orbit[0].name]
                + 1 / steps
                for name in boards.NODES
                for side in ("min", "max")
            }

        return run

    monkeypatch.setattr(study, "response", cheap)
    inputs = []
    for case in study.SETTING:
        assert study.study(case, tmp_path, 8, 22, 360)
        stem = case.replace(" ", "_")
        y = json.loads((tmp_path / f"{stem}.json").read_text())["battery_min_K"]
        assert y["range_shift_K"]["battery_resistance"] == pytest.approx([-0.5, 0.5])
        assert y["combined_shift_K"] == pytest.approx(0.5)
        assert set(y["prefixes"]) == {"4", "8"}
        assert y["nominal_dt_halving_change_K"] == pytest.approx(-1 / 720)
        assert y["nominal_ray_seed_change_K"] == 0
        with (tmp_path / f"{stem}.csv").open() as stream:
            inputs.append([[r[k] for k in study.INPUTS] for r in csv.DictReader(stream)])
    assert len(inputs[0]) == 8 and inputs[0] == inputs[1] == inputs[2]


def test_failure_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(x):
        raise RuntimeError("no periodic state")

    monkeypatch.setattr(study, "response", lambda *a, **kw: fail)
    assert not study.study("cold survival", tmp_path, 8, 22, 360)
    assert not (tmp_path / "cold_survival.json").exists()
    with (tmp_path / "cold_survival.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    assert all("no periodic state" in r["error"] and r["battery_resistance"] for r in rows)
