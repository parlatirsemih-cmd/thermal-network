"""Checks of the 3U CubeSat example (examples/cubesat_3u.py, D-020)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cubesat  # noqa: E402
from cubesat_3u_data import DATA, ILLUSTRATIVE  # noqa: E402

from thermal_network import CircularOrbit, design_environments, orbital_loads  # noqa: E402

ALTITUDE = DATA["altitude"].value


def test_every_value_has_a_source_or_is_marked_illustrative() -> None:
    for name, datum in DATA.items():
        assert datum.source.strip(), name
        assert np.isfinite(datum.value), name
        if datum.source != ILLUSTRATIVE:
            known = (
                "AFRL AZUR DELFT GOMSPACE IAU ISISPACE KALITA KAUDER KYSAT MEIJERING NIST".split()
            )
            assert any(key in datum.source for key in known), name


def test_nist_fits_at_room_temperature() -> None:
    """Values of the NIST 6061-T6 fits at 293.15 K, as used in the example."""
    assert DATA["al_conductivity"].value == pytest.approx(154.4, abs=0.1)
    assert DATA["al_specific_heat"].value == pytest.approx(943.1, abs=0.1)


@pytest.mark.parametrize("case", ["hot_combined", "cold_albedo"])
def test_unit_tables_combine_to_the_direct_loads(case: str) -> None:
    """The linear combination of the four unit tables equals orbital_loads
    called with the real surfaces and environment."""
    orbit = CircularOrbit(ALTITUDE, 40.0)
    env = design_environments(DATA["inclination"].value, 896.0)[case]
    units = cubesat.unit_tables(orbit)
    combined = cubesat.case_table(units, env)
    electric = cubesat.electric_fraction(units, env, cubesat.LOAD_W)
    direct = orbital_loads(orbit, cubesat.outer_surfaces(electric=electric), env, orbit.period)
    np.testing.assert_array_equal(combined.times, direct.times)
    for k, name in enumerate(direct.names):
        i = combined.names.index(name)
        np.testing.assert_allclose(combined.values[i], direct.values[k], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("case", ["hot_olr", "cold_olr"])
def test_cells_deliver_exactly_the_electricity_used_inside(case: str) -> None:
    """Heat into the spacecraft = absorbed sunlight + Earth IR, whatever the
    load: electricity only moves heat from the panels to the units."""
    orbit = CircularOrbit(ALTITUDE, 0.0)
    env = design_environments(DATA["inclination"].value, 1800.0)[case]
    units = cubesat.unit_tables(orbit)
    absorbed = orbital_loads(orbit, cubesat.outer_surfaces(), env, orbit.period)
    total = absorbed.mean(0.0, orbit.period).sum()
    for load in (0.0, 0.59, cubesat.LOAD_W, 4.25):
        table = cubesat.case_table(units, env, load_w=load)
        assert table.mean(0.0, orbit.period).sum() + load == pytest.approx(total, rel=1e-12)
    model = cubesat.build(dict.fromkeys(cubesat.NODES, 280.0))
    assert model.loads().sum() == pytest.approx(cubesat.LOAD_W)


def test_a_load_above_the_cell_output_is_an_error() -> None:
    orbit = CircularOrbit(ALTITUDE, 0.0)
    env = design_environments(DATA["inclination"].value, 1800.0)["cold_olr"]
    units = cubesat.unit_tables(orbit)
    limit = DATA["cell_efficiency"].value * cubesat.cell_sunlight(units, env)
    assert limit == pytest.approx(6.50, abs=0.01)
    assert cubesat.electric_fraction(units, env, limit) == pytest.approx(0.30)
    for load in (-0.1, 1.01 * limit):
        with pytest.raises(ValueError, match="cells can deliver"):
            cubesat.case_table(units, env, load_w=load)


def test_periodic_state_and_energy_consistency() -> None:
    orbit = CircularOrbit(ALTITUDE, 0.0)
    env = design_environments(DATA["inclination"].value, 128.0)["hot_albedo"]
    table = cubesat.case_table(cubesat.unit_tables(orbit), env)
    run = cubesat.periodic_run(table, orbit.period, 180)
    assert run.orbits < cubesat.MAX_ORBITS
    assert abs(run.energy_residual) < 1e-10
    assert np.abs(run.T[-1] - run.T[0]).max() < cubesat.TOL_PERIODIC


def test_mirror_beta_swaps_the_plus_and_minus_y_faces() -> None:
    env = design_environments(DATA["inclination"].value, 1800.0)["hot_olr"]
    runs = {}
    for beta in (30.0, -30.0):
        orbit = CircularOrbit(ALTITUDE, beta)
        table = cubesat.case_table(cubesat.unit_tables(orbit), env)
        runs[beta] = cubesat.periodic_run(table, orbit.period, 180).T
    mirror = [cubesat.NODES.index(n.replace("+y", "*").replace("-y", "+y").replace("*", "-y"))
              for n in cubesat.NODES]  # fmt: skip
    np.testing.assert_allclose(runs[-30.0][:, mirror], runs[30.0], atol=1e-6)


def test_modes_are_stable_and_the_battery_is_slowest() -> None:
    orbit = CircularOrbit(ALTITUDE, 0.0)
    local, modal = cubesat.time_constants(orbit, cubesat.unit_tables(orbit))
    assert np.all(modal > 0)
    assert max(local, key=lambda n: local[n]) == "battery"
    # For a symmetric J the Rayleigh quotient gives tau_slowest >= max tau_i;
    # radiation makes J slightly non-symmetric (T_j^3 vs T_i^3), so this is a
    # check of this model, not a general theorem.
    assert modal[0] >= max(local.values())


def test_beta_grid_has_the_critical_beta_and_the_range_ends() -> None:
    """The hottest orbit of a node can be at the critical beta itself (no
    eclipse, faces still well lit): it is in the grid, rounded up so that it
    has no eclipse, together with the exact ends of the reachable range."""
    grid = cubesat.betas(quick=False)
    critical = CircularOrbit(ALTITUDE, 0.0).beta_critical_deg
    b_star = min(b for b in grid if b >= critical)
    assert b_star - critical < 1e-3
    assert CircularOrbit(ALTITUDE, b_star).eclipse_intervals(1.0e4) == []
    b_max = DATA["inclination"].value + DATA["obliquity"].value
    assert max(grid) == pytest.approx(b_max, abs=1e-3) and min(grid) == -max(grid)


def test_refinement_closes_in_on_a_peak_between_grid_points() -> None:
    """Fake runs whose battery maximum peaks at beta = 31.3 deg: the beta
    steps next to the extreme are halved down to BETA_STEP_MIN."""

    def fake(key: tuple[float, str, float]) -> cubesat.Run:
        T = np.full((3, len(cubesat.NODES)), 300.0)
        T[:, cubesat.NODES.index("battery")] = 300.0 - abs(key[2] - 31.3)
        return cubesat.Run(np.zeros(3), T, 1, 0.0)

    t_of = {n: 1.0 for n in cubesat.NODES}
    results = {(1.0, "hot_olr", float(b)): fake((1.0, "hot_olr", float(b))) for b in (0, 15, 45)}
    cubesat.refine_betas(results, fake, [t_of])
    best = max(results, key=lambda key: results[key].T[:, -1].max())
    assert abs(best[2] - 31.3) <= cubesat.BETA_STEP_MIN


def test_a_run_without_periodic_state_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """No silent result after MAX_ORBITS."""
    monkeypatch.setattr(cubesat, "MAX_ORBITS", 1)
    orbit = CircularOrbit(ALTITUDE, 0.0)
    env = design_environments(DATA["inclination"].value, 128.0)["hot_albedo"]
    table = cubesat.case_table(cubesat.unit_tables(orbit), env)
    with pytest.raises(RuntimeError, match="no periodic state"):
        cubesat.periodic_run(table, orbit.period, 180)


def test_beta_refinement_limits_both_gaps_even_when_minimum_stays_put() -> None:
    def fake(key: tuple[float, str, float]) -> cubesat.Run:
        T = np.full((1, len(cubesat.NODES)), 300.0 + abs(key[2]))
        return cubesat.Run(np.zeros(1), T, 1, 0.0)

    results = {(1.0, "cold_olr", b): fake((1.0, "cold_olr", b)) for b in cubesat.betas(False)}
    t_sets = [dict.fromkeys(cubesat.NODES, 1.0)]
    _, change = cubesat.refine_betas(results, fake, t_sets)
    assert change == 0.0
    bs = sorted(key[2] for key in results)
    for _, _, b in cubesat.extreme_keys(results, t_sets[0]).values():
        i = bs.index(b)
        for j in (i - 1, i + 1):
            if 0 <= j < len(bs):
                assert abs(bs[j] - b) <= cubesat.BETA_STEP_MIN + 1e-9


def test_coarse_error_for_first_order_convergence() -> None:
    # For a coarse error of 0.12 K the two coarse-to-fine changes are
    # 0.06 and 0.09 K. Both must give the same estimate independently.
    assert cubesat.coarse_step_error(0.06, 0.0) == pytest.approx(0.12)
    assert cubesat.coarse_step_error(0.0, 0.09) == pytest.approx(0.12)
    assert cubesat.coarse_step_error(0.06, 0.09) == pytest.approx(0.12)


@pytest.mark.parametrize(("half", "quarter"), [(0.4, 0.6), (0.1, 0.4), (0.25, 0.1)])
def test_either_refinement_can_require_a_smaller_step(half: float, quarter: float) -> None:
    assert cubesat.coarse_step_error(half, quarter) >= cubesat.TOL_STEP


def test_sweep_rejects_a_step_when_only_quarter_step_detects_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first comparison alone would accept P/180. The second gives
    a coarse error estimate of 4/3 times 0.4 K, over the 0.5 K limit."""

    def fake(table: cubesat.LoadTable, period: float, n_steps: int) -> cubesat.Run:
        T = np.full((1, len(cubesat.NODES)), 300.4 if n_steps == 720 else 300.0)
        return cubesat.Run(np.zeros(1), T, 1, 0.0)

    monkeypatch.setattr(cubesat, "betas", lambda quick: [0.0])
    monkeypatch.setattr(cubesat, "periodic_run", fake)
    monkeypatch.setattr(cubesat, "MAX_STEPS", 180)
    with pytest.raises(RuntimeError, match="time step not converged"):
        cubesat.main()
