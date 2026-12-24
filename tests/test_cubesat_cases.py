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

HOT, TRANSMIT, COLD, HOT_SURVIVAL, SURVIVAL = study.MODES


def test_power_modes_add_up_to_the_published_totals() -> None:
    assert [round(m.load_w, 12) for m in study.MODES] == [4.25, 5.77, 2.25, 0.59, 0.59]
    model = boards.build(dict.fromkeys(boards.NODES, 280.0), power=SURVIVAL.power)
    assert model.loads().sum() == pytest.approx(0.59 / 0.8) == pytest.approx(SURVIVAL.draw_w)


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
    assert cube.cell_output(study.units("+x end to Sun", 0.0), env) == pytest.approx(1.73, abs=0.01)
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

    def fake(
        mode: study.Mode, attitude: str, key: study.Key, steps: int = 180, design: object = None
    ) -> cube.Run | None:
        if key[2] > 31.3:
            return None
        return cube.Run(np.zeros(1), np.full((1, len(boards.NODES)), 300.0 - key[2]), 1, 0.0)

    monkeypatch.setattr(study, "solve", fake)
    result = study.sweep(COLD, "nadir", {"battery": (1800.0,)}, [0.0, 15.0, 30.0, 45.0])
    found = result.extreme("battery")
    assert found is not None and 31.3 - cube.BETA_STEP_MIN <= found[1][2] <= 31.3
    assert result.runs[1800.0, "cold_olr", 45.0] is None


def test_a_mode_without_any_usable_orbit_has_no_extreme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "solve", lambda *args, **kwargs: None)
    result = study.sweep(HOT, "nadir", {"battery": (1800.0,)}, [0.0, 45.0])
    assert result.extreme("battery") is None and study.step_error(result) == 0.0


def test_required_attitudes_and_limits_of_each_mode() -> None:
    assert HOT.attitudes == TRANSMIT.attitudes == COLD.attitudes == study.OPERATING
    assert HOT_SURVIVAL.attitudes == SURVIVAL.attitudes == study.SURVIVING
    assert set(study.ATTITUDES) - set(study.SURVIVING) == {"+x end to Sun", "-x end to Sun"}
    assert HOT.limit("battery") == 45 and COLD.limit("battery") == 0
    # the battery is charged on every orbit that repeats (D-053)
    assert HOT_SURVIVAL.limit("battery") == 45 and SURVIVAL.limit("battery") == 0
    assert COLD.limit("long faces") == -40 and SURVIVAL.limit("obc") is None


def test_the_battery_covers_a_short_transmission_only() -> None:
    """With the cells on half of the area no orbit carries 5.77 W for ever."""
    half = boards.Design(cells=0.5)
    key = (study.ORBIT_AVERAGE, "hot_olr", 0.0)
    output = study.cell_output("nadir", key, half)
    assert output == pytest.approx(0.5 * study.cell_output("nadir", key))
    assert HOT.draw_w > output
    assert study.cell_load(HOT, "nadir", key, half) is None
    assert study.cell_load(TRANSMIT, "nadir", key, half) == output
    assert study.solve(HOT, "nadir", key, 90, half) is None
    run = study.solve(TRANSMIT, "nadir", key, 90, half)
    assert run is not None and abs(run.energy_residual) < 1e-10


def test_power_is_judged_over_an_orbit_not_in_a_short_extreme() -> None:
    """A low albedo that lasts 128 s does not empty the battery."""
    half = boards.Design(cells=0.75)
    short, average = ((t, "cold_albedo", 0.0) for t in (128.0, study.ORBIT_AVERAGE))
    low, output = (study.cell_output("nadir", key, half) for key in (short, average))
    extra = 0.5 * (low + output) - COLD.draw_w
    assert low < COLD.draw_w + extra < output
    assert study.cell_load(COLD, "nadir", short, half, extra) == low
    assert study.cell_load(COLD, "nadir", short, half, output - COLD.draw_w + 0.01) is None


def test_a_node_near_a_tabulated_time_gets_both_environments() -> None:
    """The time constant of the battery is 1832 s, but its inputs move it below 1800 s."""
    tau = study.time_constants()
    times = study.averaging_times()
    assert 1800 < tau["battery"] < 1900 and times["battery"] == (896.0, 1800.0)
    assert study.time_constants(x={"battery_capacity": 0.75})["battery"] < 1800
    # far from the next tabulated time nothing changes
    assert 170 < tau["obc"] < 412 and times["obc"] == (128.0,)
    for node, chosen in times.items():
        assert study.averaging_time(tau[node]) in chosen


def test_the_more_extreme_of_both_environments_counts() -> None:
    runs = {
        (t, "hot_olr", 0.0): cube.Run(np.zeros(1), np.full((1, len(boards.NODES)), T), 1, 0.0)
        for t, T in ((896.0, 310.0), (1800.0, 305.0), (128.0, 400.0))
    }
    sweep = study.Sweep(HOT, "nadir", {"battery": (896.0, 1800.0)}, runs=dict(runs))
    found = sweep.extreme("battery")
    assert found is not None and found[1][0] == 896.0
    assert found[0] == pytest.approx(310.0 - 273.15)
