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
            assert any(key in datum.source for key in ("KAUDER", "NIST", "IAU")), name


def test_nist_fits_at_room_temperature() -> None:
    """Values of the NIST 6061-T6 fits at 293.15 K, as used in the example."""
    assert DATA["al_conductivity"].value == pytest.approx(154.4, abs=0.1)
    assert DATA["al_specific_heat"].value == pytest.approx(943.1, abs=0.1)


@pytest.mark.parametrize("case", ["hot_combined", "cold_albedo"])
def test_unit_tables_combine_to_the_direct_loads(case: str) -> None:
    """The linear combination of the four unit tables equals orbital_loads
    called with the real surfaces and environment."""
    orbit = CircularOrbit(ALTITUDE, 40.0)
    cold = case.startswith("cold")
    env = design_environments(DATA["inclination"].value, 896.0)[case]
    combined = cubesat.case_table(cubesat.unit_tables(orbit), env, cold)
    direct = orbital_loads(orbit, cubesat.outer_surfaces(cold), env, orbit.period)
    np.testing.assert_array_equal(combined.times, direct.times)
    for k, name in enumerate(direct.names):
        i = combined.names.index(name)
        np.testing.assert_allclose(combined.values[i], direct.values[k], rtol=1e-12, atol=1e-12)


def test_periodic_state_and_energy_consistency() -> None:
    orbit = CircularOrbit(ALTITUDE, 0.0)
    env = design_environments(DATA["inclination"].value, 128.0)["hot_albedo"]
    table = cubesat.case_table(cubesat.unit_tables(orbit), env, cold=False)
    run = cubesat.periodic_run(table, orbit.period, 180)
    assert run.orbits < cubesat.MAX_ORBITS
    assert abs(run.energy_residual) < 1e-10
    assert np.abs(run.T[-1] - run.T[0]).max() < cubesat.TOL_PERIODIC


def test_mirror_beta_swaps_the_plus_and_minus_y_faces() -> None:
    env = design_environments(DATA["inclination"].value, 1800.0)["hot_olr"]
    runs = {}
    for beta in (30.0, -30.0):
        orbit = CircularOrbit(ALTITUDE, beta)
        table = cubesat.case_table(cubesat.unit_tables(orbit), env, cold=False)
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
    table = cubesat.case_table(cubesat.unit_tables(orbit), env, cold=False)
    with pytest.raises(RuntimeError, match="no periodic state"):
        cubesat.periodic_run(table, orbit.period, 180)
