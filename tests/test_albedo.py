"""Tests for the albedo factor and albedo loads (D-016)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from cap_integral import cap_integrals
from models import (
    V12_ALTITUDES,
    V12_NORMALS,
    V12_SUN_AZIMUTHS,
    V12_THETA_SS,
    V12_TOL,
    v12_sun,
)
from numpy.typing import NDArray

from thermal_network import (
    CircularOrbit,
    Environment,
    Surface,
    albedo_view_factor,
    earth_view_factor,
    orbital_loads,
)
from thermal_network.environment import local_frame
from thermal_network.orbit import EARTH_RADIUS

# Test values. A table cannot hold albedo alone (S also drives the direct
# solar load, e.g. on a nadir plate between theta_ss = 90 deg and eclipse
# entry), so the albedo load is the difference of two tables.
WITH_ALBEDO = Environment(solar_flux=1000.0, earth_ir=0.0, albedo=1.0, source_altitude=0.0)
NO_ALBEDO = Environment(solar_flux=1000.0, earth_ir=0.0, albedo=0.0, source_altitude=0.0)
NADIR, RAM = (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)


def sun_local(orbit: CircularOrbit, t: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.einsum("kij,i->kj", local_frame(orbit, t), orbit.sun_direction()))


def albedo_table(
    orbit: CircularOrbit, surf: Surface, albedo: str = "exact"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Times and albedo load of one surface over one orbit (a = 1, S = 1000)."""
    kw = {"albedo": albedo}
    on = orbital_loads(orbit, [surf], WITH_ALBEDO, orbit.period, **kw)  # type: ignore[arg-type]
    off = orbital_loads(orbit, [surf], NO_ALBEDO, orbit.period, **kw)  # type: ignore[arg-type]
    np.testing.assert_array_equal(on.times, off.times)
    return on.times, on.values[0] - off.values[0]


def f_albedo(orbit: CircularOrbit, t: NDArray[np.float64], normals: object) -> NDArray[np.float64]:
    """Exact F_a along the orbit, shape (len(t), k)."""
    H = orbit.radius / EARTH_RADIUS
    return albedo_view_factor(sun_local(orbit, t), np.atleast_2d(np.asarray(normals)), H)


# --- V-12: product grid against the fine reference --------------------------


@pytest.mark.parametrize("altitude", V12_ALTITUDES)
@pytest.mark.parametrize("theta_ss", V12_THETA_SS)
@pytest.mark.parametrize("azimuth", V12_SUN_AZIMUTHS)
def test_v12_exact_albedo_matches_fine_cap_integral(
    altitude: float, theta_ss: float, azimuth: float
) -> None:
    H = (EARTH_RADIUS + altitude) / EARTH_RADIUS
    s = v12_sun(theta_ss, azimuth)
    normals = np.array(V12_NORMALS)
    product = albedo_view_factor(s, normals, H)[0]
    reference = cap_integrals(normals, H, weight=lambda P: np.clip(P @ s, 0.0, None))
    np.testing.assert_allclose(product, reference, rtol=0.0, atol=V12_TOL)


# --- properties --------------------------------------------------------------


@pytest.mark.parametrize("source_altitude", [0.0, 30e3])
def test_exact_albedo_is_zero_inside_the_shadow_cylinder(source_altitude: float) -> None:
    """From inside the cylinder (radius R_E) no sunlit part of the source sphere
    (radius R_s >= R_E) is visible: there angle(r, s) > 90 deg + arccos(R_E / r)
    >= 90 deg + arccos(R_s / r), the edge of the visible cap. With R_s = R_E the
    two coincide, with R_s > R_E the albedo vanishes before eclipse entry."""
    for beta in (0.0, 30.0, 60.0):
        orbit = CircularOrbit(altitude=400e3, beta_deg=beta)
        entry, exit_ = orbit.eclipse_intervals(orbit.period)[0]
        t = np.linspace(entry, exit_, 51)[1:-1]
        H = orbit.radius / (EARTH_RADIUS + source_altitude)
        F = albedo_view_factor(sun_local(orbit, t), np.array(V12_NORMALS), H)
        assert np.all(F == 0.0)


def test_simple_model_formula() -> None:
    H = 1.08
    normals = np.array(V12_NORMALS)
    s = np.array([v12_sun(th, 30.0) for th in (0.0, 45.0, 89.0, 95.0)])
    F = albedo_view_factor(s, normals, H, model="simple")
    gamma = np.arccos(np.clip(-normals[:, 2], -1.0, 1.0))
    expected = np.clip(s[:, 2:3], 0.0, None) * earth_view_factor(gamma, H)[None, :]
    np.testing.assert_allclose(F, expected, rtol=1e-15)


def test_sun_side_face_gets_more_albedo_than_the_shade_side() -> None:
    """The azimuth effect the simple model misses: at beta = 60 deg the face
    towards the Sun (+orbit normal) gets about 1.57 times the orbit-average
    albedo of the opposite face; the simple model gives both the same."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=60.0)
    t = np.linspace(0.0, orbit.period, 720, endpoint=False)
    s = sun_local(orbit, t)
    faces = np.array([(0.0, 1.0, 0.0), (0.0, -1.0, 0.0)])
    H = orbit.radius / EARTH_RADIUS
    exact = albedo_view_factor(s, faces, H).mean(axis=0)
    simple = albedo_view_factor(s, faces, H, model="simple").mean(axis=0)
    assert exact[0] / exact[1] == pytest.approx(1.565, abs=0.005)
    assert simple[0] == simple[1]


def test_chunked_sum_equals_one_block(monkeypatch: pytest.MonkeyPatch) -> None:
    import thermal_network.environment as env

    orbit = CircularOrbit(altitude=500e3, beta_deg=20.0)
    s = sun_local(orbit, np.linspace(0.0, orbit.period, 1000))
    H = orbit.radius / EARTH_RADIUS
    normals = np.array(V12_NORMALS)
    blocks = albedo_view_factor(s, normals, H)  # 4 blocks of <= 256 rows
    monkeypatch.setattr(env, "ALBEDO_CHUNK", 10_000)
    whole = albedo_view_factor(s, normals, H)
    np.testing.assert_allclose(blocks, whole, rtol=1e-13, atol=1e-16)


# --- in the load table -------------------------------------------------------


def test_albedo_load_in_table() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=30.0)
    surf = Surface("p", area=0.2, absorptivity=0.7, emissivity=0.8, normal=NADIR)
    t, q = albedo_table(orbit, surf)
    F = f_albedo(orbit, t, NADIR)
    np.testing.assert_allclose(q, 0.7 * 1.0 * 1000.0 * 0.2 * F[:, 0], rtol=1e-12, atol=1e-10)


def test_simple_model_adds_terminator_kink_rows() -> None:
    """beta = 0, phase 0: theta_ss = 90 deg at u = 90 and 270 deg. A ram plate
    has its own kinks at u = 0 and 180 deg, so these rows come from albedo."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    surf = Surface("p", area=1.0, absorptivity=1.0, emissivity=1.0, normal=RAM)
    P = orbit.period
    simple = orbital_loads(orbit, [surf], WITH_ALBEDO, P, albedo="simple").times
    exact = orbital_loads(orbit, [surf], WITH_ALBEDO, P).times
    for t in (P / 4, 3 * P / 4):
        assert np.min(np.abs(simple - t)) < 1e-6
        assert np.min(np.abs(exact - t)) > 1e-3


@pytest.mark.parametrize(("normal", "measured"), [(NADIR, 8.3e-4), (RAM, 1.3e-3)])
def test_exact_albedo_chord_error_without_kink_rows(
    normal: tuple[float, float, float], measured: float
) -> None:
    """The exact F_a has no kink at theta_ss = 90 deg, so it needs no extra
    rows, but its curvature there is several times that of the peak cosine:
    at 30 s the chord error is ~1e-3 of the peak (measured 8.3e-4 nadir,
    1.3e-3 ram), not the cosine bound 1.4e-4. For comparison, the simple
    model is at 1.4e-4 with its terminator rows and 8.4e-3 without (ram)."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    surf = Surface("p", area=1.0, absorptivity=1.0, emissivity=1.0, normal=normal)
    t, q = albedo_table(orbit, surf)
    x = np.linspace(0.0, orbit.period, 6001)[1:-1]
    exact = 1000.0 * f_albedo(orbit, x, normal)[:, 0]
    error = np.abs(np.interp(x, t, q) - exact).max() / q.max()
    assert error <= 1.1 * measured


def test_ir_and_direct_solar_unchanged_by_albedo_model() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=30.0)
    surf = Surface("p", area=1.0, absorptivity=1.0, emissivity=1.0, normal=RAM)
    env = Environment(solar_flux=1000.0, earth_ir=200.0, albedo=0.0, source_altitude=0.0)
    exact = orbital_loads(orbit, [surf], env, orbit.period)
    simple = orbital_loads(orbit, [surf], env, orbit.period, albedo="simple")
    # the simple table has the same rows plus the terminator rows
    assert set(exact.times.tolist()) <= set(simple.times.tolist())
    mean_exact = float(exact.mean(0.0, orbit.period)[0])
    mean_simple = float(simple.mean(0.0, orbit.period)[0])
    assert math.isclose(mean_exact, mean_simple, rel_tol=1e-4)


def test_bad_albedo_input() -> None:
    with pytest.raises(ValueError, match="H must be > 1"):
        albedo_view_factor((0.0, 0.0, 1.0), NADIR, 1.0)
    with pytest.raises(ValueError, match="3 components"):
        albedo_view_factor((0.0, 1.0), NADIR, 1.1)
    with pytest.raises(ValueError, match="albedo model"):
        albedo_view_factor((0.0, 0.0, 1.0), NADIR, 1.1, model="fancy")  # type: ignore[arg-type]
