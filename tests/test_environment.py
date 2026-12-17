"""Tests for surfaces, the Earth view factor and the orbital load table (D-015)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from cap_integral import cap_integral, tilted_normal
from models import (
    V10_ALTITUDES,
    V10_GAMMAS,
    V10_TOL,
    V11_ALBEDO,
    V11_ALTITUDE,
    V11_BETAS,
    V11_IR,
    V11_NORMALS,
    V11_SOLAR,
    V11_TOL,
    expected_v11,
)

from thermal_network import (
    CircularOrbit,
    Environment,
    Model,
    Surface,
    earth_view_factor,
    orbital_loads,
    solve_transient,
)
from thermal_network.environment import local_frame
from thermal_network.orbit import EARTH_RADIUS

ENV = Environment(solar_flux=V11_SOLAR, earth_ir=V11_IR, albedo=V11_ALBEDO, source_altitude=0.0)
# direct solar only, and IR only
NO_IR = Environment(solar_flux=V11_SOLAR, earth_ir=0.0, albedo=0.0, source_altitude=0.0)
NO_SUN = Environment(solar_flux=0.0, earth_ir=V11_IR, albedo=V11_ALBEDO, source_altitude=0.0)
ZENITH, NADIR, RAM = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)


def plate(normal: tuple[float, float, float], node: str = "p", area: float = 0.1) -> Surface:
    return Surface(node, area=area, absorptivity=0.6, emissivity=0.8, normal=normal)


# --- V-10: closed form against the cap integral -----------------------------


@pytest.mark.parametrize("altitude", V10_ALTITUDES)
@pytest.mark.parametrize("gamma_deg", V10_GAMMAS)
def test_v10_view_factor_matches_cap_integral(altitude: float, gamma_deg: float) -> None:
    H = (EARTH_RADIUS + altitude) / EARTH_RADIUS
    gamma = math.radians(gamma_deg)
    closed = float(earth_view_factor(gamma, H)[0])
    numeric = cap_integral(tilted_normal(gamma), H)
    assert abs(closed - numeric) <= V10_TOL


def test_view_factor_limits() -> None:
    H = 1.1
    phi = math.asin(1.0 / H)
    assert earth_view_factor(0.0, H)[0] == pytest.approx(1.0 / H**2, rel=1e-15)
    assert earth_view_factor(math.pi / 2 + phi, H)[0] == 0.0
    assert earth_view_factor(math.pi, H)[0] == 0.0
    # continuous where the cap starts to drop behind the surface
    edge = math.pi / 2 - phi
    below, above = earth_view_factor([edge - 1e-9, edge + 1e-9], H)
    assert above == pytest.approx(below, abs=1e-8)


def test_view_factor_decreases_with_tilt() -> None:
    F = earth_view_factor(np.linspace(0.0, math.pi, 721), 1.0627)
    assert np.all(np.diff(F) <= 1e-15)


def test_view_factor_rejects_h_at_or_below_one() -> None:
    with pytest.raises(ValueError, match="H must be > 1"):
        earth_view_factor(0.0, 1.0)


# --- local frame ------------------------------------------------------------


def test_local_frame_is_right_handed_and_orthonormal() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=40.0, phase_deg=25.0)
    frames = local_frame(orbit, np.linspace(0.0, orbit.period, 13))
    for F in frames:
        np.testing.assert_allclose(F.T @ F, np.eye(3), atol=1e-15)
        assert np.linalg.det(F) == pytest.approx(1.0, abs=1e-15)


def test_ram_axis_is_the_velocity() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    t, dt = 1000.0, 1e-3
    velocity = (orbit.position(t + dt) - orbit.position(t - dt))[0] / (2 * dt)
    ram = local_frame(orbit, t)[0, :, 0]
    np.testing.assert_allclose(ram, velocity / np.linalg.norm(velocity), atol=1e-9)


# --- V-11: orbit-average solar load from the table --------------------------


@pytest.mark.parametrize("beta", V11_BETAS)
@pytest.mark.parametrize("normal", V11_NORMALS)
def test_v11_orbit_average_solar(beta: float, normal: tuple[float, float, float]) -> None:
    orbit = CircularOrbit(altitude=V11_ALTITUDE, beta_deg=beta)
    s = plate(normal)
    table = orbital_loads(orbit, [s], NO_IR, orbit.period)
    mean = float(table.mean(0.0, orbit.period)[0])
    scale = s.absorptivity * V11_SOLAR * s.area
    expected = expected_v11(normal, beta, orbit.eclipse_half_angle)
    assert mean / scale == pytest.approx(expected, rel=V11_TOL)


# --- loads and table structure ----------------------------------------------


def test_zenith_plate_peaks_at_orbit_noon() -> None:
    """beta = 0, phase 0: the Sun is overhead at t = 0 (orbit noon)."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    s = plate(ZENITH)
    table = orbital_loads(orbit, [s], NO_IR, orbit.period)
    q = table.values[0]
    assert q[0] == pytest.approx(s.absorptivity * V11_SOLAR * s.area, rel=1e-12)
    assert q.argmax() == 0


def test_ir_is_constant_and_matches_view_factor() -> None:
    orbit = CircularOrbit(altitude=600e3, beta_deg=20.0)
    s = plate(NADIR)
    table = orbital_loads(orbit, [s], NO_SUN, orbit.period)
    F = 1.0 / (orbit.radius / EARTH_RADIUS) ** 2
    np.testing.assert_allclose(table.values[0], s.emissivity * V11_IR * s.area * F, rtol=1e-14)


def test_surfaces_on_one_node_add() -> None:
    """Two plates of area A facing the same way = one plate of area 2A."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=30.0)
    two = orbital_loads(orbit, [plate(RAM, area=0.1), plate(RAM, area=0.1)], ENV, orbit.period)
    one = orbital_loads(orbit, [plate(RAM, area=0.2)], ENV, orbit.period)
    np.testing.assert_allclose(two.values, one.values, rtol=1e-14)


def test_ram_and_wake_plates_get_the_ir_of_one_double_plate() -> None:
    """Both sideways (gamma = 90 deg): same IR as one sideways plate of 2A.
    This does not hold for nadir + zenith: the zenith plate sees no Earth."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=30.0)
    pair = orbital_loads(orbit, [plate(RAM), plate((-1.0, 0.0, 0.0))], NO_SUN, orbit.period)
    double = orbital_loads(orbit, [plate(RAM, area=0.2)], NO_SUN, orbit.period)
    np.testing.assert_allclose(pair.values, double.values, rtol=1e-14)


def test_table_has_eclipse_jumps_kinks_and_max_spacing() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    s = plate(RAM)
    table = orbital_loads(orbit, [s], NO_IR, 2 * orbit.period, max_dt=30.0)
    t, q = table.times, table.values[0]
    assert np.diff(t).max() <= 30.0 + 1e-9

    # each eclipse entry and exit is a jump: the time appears twice
    for entry, exit_ in orbit.eclipse_intervals(2 * orbit.period):
        for edge in (entry, exit_):
            if 0.0 < edge < 2 * orbit.period:
                assert np.count_nonzero(t == edge) == 2
    # the ram plate is lit at eclipse exit (u = 180 + a deg), dark just before
    entry, exit_ = orbit.eclipse_intervals(2 * orbit.period)[0]
    i = np.flatnonzero(t == exit_)
    assert q[i[0]] == 0.0 and q[i[1]] > 0.0
    # the ram plate's incidence crosses zero at u = 0 (orbit noon): a kink row
    assert np.min(np.abs(t - orbit.period)) < 1e-6


def test_table_interpolation_error_within_cosine_bound() -> None:
    """Between rows the table is linear. With the kink and jump rows, the
    pointwise error is the chord error of a cosine, <= (omega max_dt)^2 / 8 of
    the peak. Without the kink rows it would be ~ omega max_dt / 4 near the kink."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    # ram tilted 40 deg up: kinks at u = 40 deg (sunlit, between grid points) and 220 deg
    s = plate((math.cos(math.radians(40.0)), 0.0, math.sin(math.radians(40.0))))
    max_dt = 30.0
    table = orbital_loads(orbit, [s], NO_IR, orbit.period, max_dt=max_dt)
    t, q = table.times, table.values[0]

    x = np.linspace(0.0, orbit.period, 200_001)[1:-1]
    x = x[~np.isin(x, t)]
    i = np.searchsorted(t, x, side="right") - 1  # t[i] <= x < t[i + 1]
    interpolated = q[i] + (q[i + 1] - q[i]) * (x - t[i]) / (t[i + 1] - t[i])
    cos_sun = np.clip(local_frame(orbit, x) @ np.asarray(s.normal) @ orbit.sun_direction(), 0, None)
    exact = s.absorptivity * V11_SOLAR * s.area * cos_sun * ~orbit.in_shadow(x)
    peak = s.absorptivity * V11_SOLAR * s.area
    omega = 2.0 * math.pi / orbit.period
    assert np.abs(interpolated - exact).max() / peak <= (omega * max_dt) ** 2 / 8


def _sun_facing_at_start(orbit: CircularOrbit) -> Surface:
    """A plate facing the Sun at t = 0, fixed in the local frame."""
    normal = local_frame(orbit, 0.0)[0].T @ orbit.sun_direction()
    return Surface("p", area=1.0, absorptivity=1.0, emissivity=1.0, normal=tuple(normal))


def _exact_mean(orbit: CircularOrbit, surface: Surface, t0: float, t1: float) -> float:
    """Mean of the exact load over [t0, t1], midpoint rule on 30 000 points.
    The points stay > 1e-3 s from the ends, far from rounding at an edge."""
    n = 30_000
    x = t0 + (np.arange(n) + 0.5) * (t1 - t0) / n
    n_orbit = local_frame(orbit, x) @ np.asarray(surface.normal)
    cos_sun = np.clip(n_orbit @ orbit.sun_direction(), 0.0, None)
    return float(np.mean(V11_SOLAR * cos_sun * ~orbit.in_shadow(x)))


@pytest.mark.parametrize("beta", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("edge", ["entry", "exit"])
def test_run_starting_and_ending_on_an_eclipse_edge(beta: float, edge: str) -> None:
    """A run that starts exactly at an eclipse entry (a natural worst-case
    choice) or exit, and ends there one orbit later. At such an edge in_shadow
    can go either way by rounding; the first and last 30 s must not."""
    a = CircularOrbit(altitude=400e3, beta_deg=beta).eclipse_half_angle
    u0 = math.pi - a if edge == "entry" else math.pi + a
    orbit = CircularOrbit(altitude=400e3, beta_deg=beta, phase_deg=math.degrees(u0))
    s = _sun_facing_at_start(orbit)
    P = orbit.period
    table = orbital_loads(orbit, [s], NO_IR, P)
    for t0, t1 in ((0.0, 30.0), (P - 30.0, P)):
        expected = _exact_mean(orbit, s, t0, t1)
        assert float(table.mean(t0, t1)[0]) == pytest.approx(expected, rel=1e-4, abs=1e-6)


def test_table_drives_solve_transient() -> None:
    """A thin plate radiating to space through Surface.add_to, one orbit."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    s = plate(ZENITH)
    m = Model()
    m.add_node("p", capacitance=200.0, T0=280.0)
    m.add_boundary("space", T=3.0)
    link = s.add_to(m)
    assert link.R == pytest.approx(s.emissivity * s.area)
    table = orbital_loads(orbit, [s], ENV, orbit.period)
    # solve_transient needs t_end = n * dt; the orbit period is not a round number
    t_end = 10.0 * math.floor(orbit.period / 10.0)
    t, T = solve_transient(m, t_end, dt=10.0, loads=table)
    T_p = T[:, m.index("p")]
    assert np.all(np.isfinite(T_p))
    assert T_p.argmax() < T_p.size // 2  # warmest in the sunlit half


# --- input checks -----------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"area": 0.0}, "area"),
        ({"absorptivity": 1.1}, "absorptivity"),
        ({"emissivity": -0.1}, "emissivity"),
        ({"normal": (0.0, 0.0, 0.0)}, "normal"),
        ({"normal": (1.0, 0.0)}, "normal"),
    ],
)
def test_bad_surface(kwargs: dict[str, object], match: str) -> None:
    args: dict[str, object] = {
        "node": "p",
        "area": 0.1,
        "absorptivity": 0.5,
        "emissivity": 0.5,
        "normal": ZENITH,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        Surface(**args)  # type: ignore[arg-type]


def test_normal_is_normalised() -> None:
    assert plate((0.0, 0.0, 5.0)).normal == (0.0, 0.0, 1.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("solar_flux", -1.0),
        ("earth_ir", -1.0),
        ("albedo", -0.1),
        ("albedo", 1.1),
        ("source_altitude", -1.0),
    ],
)
def test_bad_environment(field: str, value: float) -> None:
    values = {"solar_flux": 1.0, "earth_ir": 1.0, "albedo": 0.3, "source_altitude": 0.0}
    values[field] = value
    with pytest.raises(ValueError, match=field):
        Environment(**values)


def test_orbital_loads_bad_input() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    with pytest.raises(ValueError, match="at least one surface"):
        orbital_loads(orbit, [], ENV, 100.0)
    with pytest.raises(ValueError, match="t_end"):
        orbital_loads(orbit, [plate(ZENITH)], ENV, 0.0)
    with pytest.raises(ValueError, match="max_dt"):
        orbital_loads(orbit, [plate(ZENITH)], ENV, 100.0, max_dt=0.0)
    with pytest.raises(ValueError, match="albedo model"):
        orbital_loads(orbit, [plate(ZENITH)], ENV, 100.0, albedo="fancy")  # type: ignore[arg-type]


def test_surface_without_emissivity_adds_no_link() -> None:
    """eps = 0 emits nothing: no link (R = 0 is not a link), but the surface
    still absorbs sunlight through its loads."""
    m = Model()
    m.add_node("p", capacitance=1.0, T0=300.0)
    m.add_boundary("space", T=3.0)
    assert Surface("p", 1.0, 0.5, 0.0, (0.0, 0.0, 1.0)).add_to(m) is None
    assert m.radiative_links == []


@pytest.mark.parametrize(
    ("phase", "orbits"),
    [
        (-180 / 186, 1),  # both roots in a single grid cell
        (0.0, 1),  # pulse split across the endpoints
        (-360 / 186, 1),  # peak on a grid point
        (-360 / 186 - 0.478, 1),  # first root just before a grid point
        (-360 / 186 - 0.479, 1),  # first root just after it
        (0.0, 3),  # include the complete interior pulses, too
    ],
)
def test_grazing_solar_energy(phase: float, orbits: int) -> None:
    """A full orbit has the same energy at any initial phase. For incidence
    a cos u - b on this 1 m^2 plate the integral is S P / pi (a sin z - b z)
    with cos z = b / a. The positive lobe is entirely outside eclipse."""
    o = CircularOrbit(400e3, 45.0, phase_deg=phase)
    angle = np.deg2rad(44.999)
    surf = Surface("p", 1.0, 1.0, 1.0, (0.0, -np.sin(angle), np.cos(angle)))
    env = Environment(1360.0, 0.0, 0.0, 0.0)
    a = np.cos(angle) * np.cos(np.pi / 4)
    b = np.sin(angle) * np.sin(np.pi / 4)
    z = np.arccos(b / a)
    exact = 1360.0 * o.period / np.pi * (a * np.sin(z) - b * z)
    table = orbital_loads(o, [surf], env, orbits * o.period, max_dt=30.0, albedo="simple")
    for i in range(orbits):
        energy = table.mean(i * o.period, (i + 1) * o.period)[0] * o.period
        assert energy == pytest.approx(exact, rel=1e-3)
