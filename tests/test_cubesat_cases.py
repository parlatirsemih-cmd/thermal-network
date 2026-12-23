"""Checks of the 3U case list (examples/cubesat_cases.py, D-040)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402
import cubesat_boards as boards  # noqa: E402
import cubesat_cases as study  # noqa: E402

from thermal_network import CircularOrbit, design_environments, orbital_loads  # noqa: E402

HOT, TRANSMIT, COLD, SURVIVAL = study.MODES


def test_power_modes_add_up_to_the_published_totals() -> None:
    assert [round(m.load_w, 12) for m in study.MODES] == [4.25, 5.77, 2.25, 0.59]
    model = boards.build(dict.fromkeys(boards.NODES, 280.0), power=SURVIVAL.power)
    assert model.loads().sum() == pytest.approx(0.59)


@pytest.mark.parametrize("attitude", study.ATTITUDES)
def test_unit_tables_follow_the_attitude(attitude: str) -> None:
    """Same loads as orbital_loads with the real surfaces and attitude."""
    orbit = CircularOrbit(400e3, 40.0)
    env = design_environments(51.6, 1800.0)["cold_olr"]
    units = study.units(attitude, 40.0)
    combined = cube.case_table(units, env, load_w=0.3)
    electric = cube.electric_fraction(units, env, 0.3)
    direct = orbital_loads(
        orbit,
        cube.outer_surfaces(electric=electric),
        env,
        orbit.period,
        attitude=study.ATTITUDES[attitude](orbit),
    )
    np.testing.assert_array_equal(combined.times, direct.times)
    rows = [combined.names.index(name) for name in direct.names]
    np.testing.assert_allclose(combined.values[rows], direct.values, rtol=1e-12, atol=1e-12)


def test_cells_turned_away_from_the_sun_carry_only_the_survival_load() -> None:
    """End face to the Sun: the cells see reflected sunlight only."""
    key = (1800.0, "cold_olr", 0.0)
    env = design_environments(51.6, 1800.0)["cold_olr"]
    assert cube.cell_output(study.units("+x end to Sun", 0.0), env) == pytest.approx(1.44, abs=0.01)
    assert study.solve(COLD, "+x end to Sun", key) is None
    run = study.solve(SURVIVAL, "+x end to Sun", key)
    assert run is not None and abs(run.energy_residual) < 1e-10


@pytest.mark.parametrize("attitude", [a for a in study.ATTITUDES if a not in study.BOTH_SIGNS])
def test_the_sign_of_beta_only_swaps_opposite_faces(attitude: str) -> None:
    """The case list runs beta >= 0 only in these attitudes."""
    runs = [study.solve(SURVIVAL, attitude, (1800.0, "cold_olr", b)) for b in (30.0, -30.0)]
    a, b = (run.T for run in runs if run is not None)
    np.testing.assert_allclose(a[:, 6:], b[:, 6:], atol=2e-3)  # units, battery
    for pair in ((0, 1), (2, 3), (4, 5)):
        ends = [sorted(T[:, k].min() for k in pair) for T in (a, b)]
        np.testing.assert_allclose(ends[0], ends[1], atol=2e-3)


def test_refinement_follows_an_extreme_to_the_edge_of_enough_power(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fake orbits that get colder with beta and lack power above 31.3 deg."""

    def fake(mode: study.Mode, attitude: str, key: study.Key, steps: int = 180) -> cube.Run | None:
        if key[2] > 31.3:
            return None
        return cube.Run(np.zeros(1), np.full((1, len(boards.NODES)), 300.0 - key[2]), 1, 0.0)

    monkeypatch.setattr(study, "solve", fake)
    result = study.sweep(COLD, "nadir", {"battery": 1800.0}, [0.0, 15.0, 30.0, 45.0])
    found = result.extreme("battery")
    assert found is not None and 31.3 - cube.BETA_STEP_MIN <= found[1][2] <= 31.3
    assert result.runs[1800.0, "cold_olr", 45.0] is None


def test_a_mode_without_any_usable_orbit_has_no_extreme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "solve", lambda *args: None)
    result = study.sweep(HOT, "nadir", {"battery": 1800.0}, [0.0, 45.0])
    assert result.extreme("battery") is None and study.step_error(result) == 0.0
