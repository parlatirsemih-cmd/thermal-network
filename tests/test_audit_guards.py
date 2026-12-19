"""Regression cases for the independent review of 81e81ba."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from thermal_network import Model, albedo_view_factor, earth_view_factor, radiosity_R, solve_steady

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402


@pytest.mark.parametrize("km", [200, 400, 500, 1000, 35786])
def test_grazing_view_roundoff(km: int) -> None:
    H = 1 + km * 1000 / 6378137
    a = math.asin(1 / H)
    lo, hi = math.pi / 2 - a, math.pi / 2 + a
    with np.errstate(invalid="raise"):
        v = earth_view_factor([np.nextafter(lo, hi), np.nextafter(hi, lo)], H)
    assert np.all((v >= 0) & (v <= 1 / H**2))
    np.testing.assert_allclose(v, [math.cos(lo) / H**2, 0], atol=2e-14, rtol=0)


@pytest.mark.parametrize("angle", [-1, 90, math.nan, math.inf])
def test_gamma_domain(angle: float) -> None:
    with pytest.raises(ValueError, match="gamma"):
        earth_view_factor(angle, 1.1)


@pytest.mark.parametrize("bad", [[0, 0, 0], [0, 0, 2], [0, 0, np.nan]])
def test_direct_albedo_validates_vectors(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="unit"):
        albedo_view_factor([0, 0, 1], bad, 1.06)
    with pytest.raises(ValueError, match="unit"):
        albedo_view_factor(bad, [0, 0, -1], 1.06, model="simple")


def test_small_pair_must_also_be_reciprocal() -> None:
    F = np.array([[0, 0.99, 0], [0.99, 0, 0], [0.90, 0, 0]])
    with pytest.raises(ValueError, match="reciprocal"):
        radiosity_R([1, 1, 1e-8], np.ones(3), F)
    F[0, 2] = 9e-9
    R, space = radiosity_R([1, 1, 1e-8], np.ones(3), F)
    np.testing.assert_allclose(R.sum(axis=1) + space, [1.0, 1.0, 1e-8], atol=0, rtol=1e-13)


def test_infinite_tolerance_must_not_terminate_steady_solve() -> None:
    m = Model()
    m.add_node("panel", 100, 200, q=10)
    m.add_boundary("space", 3.0)
    m.add_radiative_link("panel", "space", 0.01)
    with pytest.raises(ValueError, match="tol"):
        solve_steady(m, tol=math.inf)


def test_preview_covers_both_critical_betas() -> None:
    grid = cube.betas(True)
    assert min(grid) == -max(grid) and 0 in grid
    critical = cube.CircularOrbit(400e3, 0).beta_critical_deg
    assert 0 <= max(grid) - critical < 0.001
