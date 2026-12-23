"""Integration checks for the paired 3U study."""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402
import cubesat_uncertainty as study  # noqa: E402

from thermal_network import orbital_loads  # noqa: E402


@pytest.mark.parametrize("case", study.CASES)
def test_optics_enter_both_loads_and_emission(case):
    x = cube.ThermalInputs(alpha=0.84, eps=0.80, G=0.046, C=231)
    orbit = cube.CircularOrbit(400e3, study.CASES[case])
    env = cube.design_environments(51.6, 1800)[case]
    units = cube.unit_tables(orbit)
    combined = cube.case_table(units, env, params=x)
    electric = cube.electric_fraction(units, env, cube.LOAD_W)
    surfaces = cube.outer_surfaces(x, electric)
    direct = orbital_loads(orbit, surfaces, env, orbit.period)
    np.testing.assert_array_equal(combined.times, direct.times)
    np.testing.assert_allclose(combined.values, direct.values, rtol=1e-12, atol=1e-12)
    model = cube.build(dict.fromkeys(cube.NODES, 280.0), params=x)
    assert model.nodes[model.index("battery")].capacitance == 231
    assert [g.G for g in model.conductors if "battery" in (g.a, g.b)] == [0.046]
    for s in surfaces:
        if s.node in cube.LONG:
            assert s.absorptivity == pytest.approx(0.84 - electric)
            assert s.emissivity == 0.80
        else:
            assert s.emissivity == cube.value("end_eps")
        (r,) = [r for r in model.radiative_links if r.a == s.node and r.b == "space"]
        assert r.R == pytest.approx(s.emissivity * s.area)


@pytest.mark.parametrize(
    "k,v",
    [
        ("alpha", 0.24),
        ("alpha", 1.01),
        ("eps", 0),
        ("eps", np.nan),
        ("G", np.inf),
        ("G", -1),
        ("C", 0),
    ],
)
def test_bad_physical_inputs(k, v):
    with pytest.raises(ValueError):
        cube.ThermalInputs(**{k: v})


def test_check_units_and_full_support(tmp_path, monkeypatch):
    p = study.INPUTS["G"]
    monkeypatch.setitem(study.INPUTS, "G", replace(p, unit="W"))
    with pytest.raises(ValueError, match="units"):
        study.save_settings(tmp_path, 8, 2, 90)
    monkeypatch.setitem(study.INPUTS, "G", replace(p, half_width=p.nominal))
    with pytest.raises(ValueError, match="positive"):
        study.save_settings(tmp_path, 8, 2, 90)


def test_nominal_battery_minimum():
    """Regression only: a changed model shows up here, a wrong one does not."""
    result = study.response("cold_olr", steps=720)(study.NOMINAL)
    assert len(result) == 16
    assert result["battery_min_K"] == pytest.approx(255.718834, abs=1e-5)


def test_study_pairing_and_exports(tmp_path, monkeypatch):
    def cheap(case, *, steps, ray_seed=study.RAY_SEED):
        def run(x):
            return {
                f"{name}_{side}_K": 290 + x["C"] + study.CASES[case] + 1 / steps
                for name in cube.NODES
                for side in ("min", "max")
            }

        return run

    monkeypatch.setattr(study, "response", cheap)
    inputs = []
    for case in study.CASES:
        assert study.study(case, tmp_path, 8, 22, 360)
        report = json.loads((tmp_path / f"{case}.json").read_text())
        y = report["battery_min_K"]
        assert y["rank_by_abs_effect"][0] == "C"
        assert set(y["prefixes"]) == {"2", "4", "8"}
        assert y["nominal_dt_halving_change_K"] == pytest.approx(-1 / 720)
        assert y["nominal_ray_seed_change_K"] == 0
        with (tmp_path / f"{case}.csv").open() as stream:
            inputs.append([[r[k] for k in study.INPUTS] for r in csv.DictReader(stream)])
    assert len(inputs[0]) == 8 and inputs[0] == inputs[1]


def test_failure_csv(tmp_path, monkeypatch):
    def fail(x):
        raise RuntimeError("no periodic state")

    monkeypatch.setattr(study, "response", lambda *a, **kw: fail)
    assert not study.study("cold_olr", tmp_path, 8, 22, 360)
    assert not (tmp_path / "cold_olr.json").exists()
    with (tmp_path / "cold_olr.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8 and all("no periodic state" in r["error"] and r["G"] for r in rows)
