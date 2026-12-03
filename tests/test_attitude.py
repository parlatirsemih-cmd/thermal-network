"""Tests for attitudes fixed in the local or the inertial frame (D-019)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from thermal_network import (
    Attitude,
    CircularOrbit,
    Environment,
    Surface,
    albedo_view_factor,
    earth_view_factor,
    orbital_loads,
)
from thermal_network.environment import _local_normals, local_frame
from thermal_network.orbit import EARTH_RADIUS

SUN_ONLY = Environment(1000.0, 0.0, 0.0, source_altitude=0.0)
IR_ONLY = Environment(0.0, 1000.0, 0.0, source_altitude=0.0)
FULL = Environment(1361.0, 240.0, 0.3, source_altitude=30e3, sza_correction=True)
BOX = (
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
)


def yaw(angle_deg: float) -> NDArray[np.float64]:
    """Rotation about body z, body -> frame."""
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def plate(normal: tuple[float, float, float], node: str = "p") -> Surface:
    return Surface(node, area=1.0, absorptivity=1.0, emissivity=1.0, normal=normal)


# --- the Attitude class ---------------------------------------------------------


def test_nadir_is_the_identity_in_the_local_frame() -> None:
    att = Attitude.nadir()
    assert att.frame == "local"
    np.testing.assert_array_equal(att.matrix, np.eye(3))


@pytest.mark.parametrize(
    ("matrix", "match"),
    [
        (np.diag([1.0, 1.0, 2.0]), "orthonormal"),
        (np.diag([1.0, 1.0, -1.0]), "determinant"),  # a reflection
        (np.eye(2), "3 x 3"),
    ],
)
def test_rotation_is_checked(matrix: NDArray[np.float64], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Attitude.local(matrix)


def test_bad_frame() -> None:
    with pytest.raises(ValueError, match="frame"):
        Attitude("body", Attitude.nadir().rotation)  # type: ignore[arg-type]


@pytest.mark.parametrize("beta", [-90.0, -60.0, 0.0, 30.0, 89.0, 90.0])
def test_sun_pointing_primary_axis_points_at_the_sun(beta: float) -> None:
    orbit = CircularOrbit(altitude=500e3, beta_deg=beta)
    att = Attitude.sun_pointing(orbit, primary=(0.0, 0.0, 1.0), secondary=(0.0, 1.0, 0.0))
    R, s = att.matrix, orbit.sun_direction()
    assert att.frame == "inertial"
    assert float(R[:, 2] @ s) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("beta", [0.0, 30.0, 89.0])
def test_sun_pointing_secondary_axis_towards_the_orbit_normal(beta: float) -> None:
    orbit = CircularOrbit(altitude=500e3, beta_deg=beta)
    R = Attitude.sun_pointing(orbit).matrix
    normal = np.array([0.0, 0.0, 1.0])
    s = orbit.sun_direction()
    closest = normal - (normal @ s) * s
    np.testing.assert_allclose(R[:, 1], closest / np.linalg.norm(closest), atol=1e-12)


@pytest.mark.parametrize(("beta", "expected"), [(90.0, -1.0), (-90.0, 1.0)])
def test_sun_pointing_at_beta_90_uses_the_limit(beta: float, expected: float) -> None:
    """The Sun is on the orbit normal: the secondary axis goes to
    -sign(beta) times orbit noon, the limit of the regular case."""
    R = Attitude.sun_pointing(CircularOrbit(altitude=500e3, beta_deg=beta)).matrix
    np.testing.assert_allclose(R[:, 1], [expected, 0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("eps", [1e-4, 1e-8])
def test_sun_pointing_is_continuous_at_beta_90(sign: float, eps: float) -> None:
    """No 180 deg flip between beta = 90 - eps (regular case for 1e-4, the
    fallback for 1e-8, where |cos beta| < 1e-9) and beta = 90 exactly."""
    near = Attitude.sun_pointing(CircularOrbit(500e3, sign * (90.0 - eps))).matrix
    at = Attitude.sun_pointing(CircularOrbit(500e3, sign * 90.0)).matrix
    np.testing.assert_allclose(near, at, atol=1e-5)


def test_sun_pointing_rejects_parallel_axes() -> None:
    with pytest.raises(ValueError, match="parallel"):
        Attitude.sun_pointing(CircularOrbit(500e3, 0.0), primary=(0, 0, 1), secondary=(0, 0, 2))


# --- loads ------------------------------------------------------------------------


def test_default_attitude_is_nadir() -> None:
    orbit = CircularOrbit(altitude=500e3, beta_deg=40.0)
    box = [plate(n, node=str(i)) for i, n in enumerate(BOX)]
    default = orbital_loads(orbit, box, FULL, orbit.period)
    nadir = orbital_loads(orbit, box, FULL, orbit.period, attitude=Attitude.nadir())
    np.testing.assert_array_equal(default.times, nadir.times)
    np.testing.assert_array_equal(default.values, nadir.values)


def test_yaw_90_moves_the_body_x_face_to_the_orbit_normal() -> None:
    """With v_local = R v_body and R a +90 deg yaw, body +x is local +y (the
    Sun side at beta > 0). The transposed matrix would give local -y, which
    gets a different load at beta = 40 deg, so this catches a transpose."""
    orbit = CircularOrbit(altitude=500e3, beta_deg=40.0)
    yawed = orbital_loads(
        orbit, [plate((1.0, 0.0, 0.0))], FULL, orbit.period, attitude=Attitude.local(yaw(90.0))
    )
    plus_y = orbital_loads(orbit, [plate((0.0, 1.0, 0.0))], FULL, orbit.period)
    minus_y = orbital_loads(orbit, [plate((0.0, -1.0, 0.0))], FULL, orbit.period)
    np.testing.assert_allclose(yawed.values, plus_y.values, rtol=1e-12, atol=1e-9)
    assert not np.allclose(yawed.values, minus_y.values)


@pytest.mark.parametrize("beta", [0.0, 40.0, 75.0])
def test_sun_pointing_face_gets_constant_direct_solar(beta: float) -> None:
    """Normal and Sun turn together in the local frame: n . s = 1 while
    sunlit, 0 in eclipse, and no kink rows are added."""
    orbit = CircularOrbit(altitude=500e3, beta_deg=beta)
    att = Attitude.sun_pointing(orbit)
    table = orbital_loads(orbit, [plate((0.0, 0.0, 1.0))], SUN_ONLY, orbit.period, attitude=att)
    q = table.values[0]
    assert np.all((np.abs(q - 1000.0) < 1e-9) | (q == 0.0))
    eclipses = orbit.eclipse_intervals(orbit.period)
    sunlit = orbit.period - sum(b - a for a, b in eclipses)
    assert float(table.mean(0.0, orbit.period)[0]) * orbit.period == pytest.approx(
        1000.0 * sunlit, rel=1e-12
    )
    grid = np.linspace(0.0, orbit.period, math.ceil(orbit.period / 30.0) + 1)
    jumps = [t for ab in eclipses for t in ab if 0.0 < t < orbit.period]
    assert set(np.unique(table.times).tolist()) == set(
        np.unique(np.concatenate([grid, jumps])).tolist()
    )


def test_inertial_ir_and_albedo_follow_the_rotating_normal() -> None:
    """Row by row, an inertial face gets the IR and exact albedo of a face
    fixed in the local frame along its current direction."""
    orbit = CircularOrbit(altitude=500e3, beta_deg=40.0)
    att = Attitude.inertial(np.eye(3))
    faces = np.array(BOX)
    t = np.linspace(0.0, orbit.period, 37)
    n_local = _local_normals(orbit, att, faces, t)
    s_local = np.einsum("kij,i->kj", local_frame(orbit, t), orbit.sun_direction())
    H = orbit.radius / (EARTH_RADIUS + 30e3)
    per_row = albedo_view_factor(s_local, n_local, H)
    one_by_one = np.array([albedo_view_factor(s_local[r], n_local[r], H)[0] for r in range(t.size)])
    np.testing.assert_allclose(per_row, one_by_one, rtol=1e-13, atol=1e-15)
    simple = albedo_view_factor(s_local, n_local, H, model="simple")
    gamma = np.arccos(np.clip(-n_local[..., 2], -1.0, 1.0))
    F_E = earth_view_factor(gamma.ravel(), H).reshape(gamma.shape)
    np.testing.assert_allclose(simple, np.clip(s_local[:, 2:3], 0.0, None) * F_E, rtol=1e-15)


def test_inertial_ir_chord_error_stays_within_the_cosine_bound() -> None:
    """IR on an inertial face varies with gamma(t). Measured at 400 km: the
    largest chord error between 30 s rows is at the peak (gamma = 0, where F_E
    is a cosine), (omega dt)^2 / 8 = 1.43e-4; near the edge where F_E goes to
    zero it is smaller (6.5e-5), so no extra rows are needed."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=30.0)
    att = Attitude.inertial(np.eye(3))
    face = (1.0, 0.0, 0.0)
    table = orbital_loads(orbit, [plate(face)], IR_ONLY, orbit.period, attitude=att)
    t, q = table.times, table.values[0]
    x = np.linspace(0.0, orbit.period, 40_001)[1:-1]
    n = _local_normals(orbit, att, np.array([face]), x)[:, 0, :]
    exact = 1000.0 * earth_view_factor(
        np.arccos(np.clip(-n[:, 2], -1.0, 1.0)), orbit.radius / EARTH_RADIUS
    )
    omega = 2.0 * math.pi / orbit.period
    assert np.abs(np.interp(x, t, q) - exact).max() / q.max() <= 1.01 * (omega * 30.0) ** 2 / 8.0


def test_local_attitude_kinks_follow_the_rotated_normal() -> None:
    """A ram face yawed by 45 deg towards the orbit normal: in the local frame
    n = (1, 1, 0) / sqrt(2), so n . s = cos(beta) (-sin u) / sqrt(2) +
    sin(beta) / sqrt(2) is zero at sin u = tan(beta). At beta = 30 deg that is
    u = 35.26 and 144.74 deg, between grid points; both must be table rows."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=30.0)
    ram = plate((1.0, 0.0, 0.0))
    table = orbital_loads(orbit, [ram], SUN_ONLY, orbit.period, attitude=Attitude.local(yaw(45.0)))
    u = math.asin(math.tan(math.radians(30.0)))
    for angle in (u, math.pi - u):
        t_kink = angle / (2.0 * math.pi) * orbit.period
        assert np.min(np.abs(table.times - t_kink)) < 1e-6
