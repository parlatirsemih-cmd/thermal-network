"""Seasonal snapshots and a panel with two external faces (D-030)."""

from dataclasses import replace

import numpy as np
import pytest
from models import V21_TOL, V22_TOL, v21_betas, v22_powers

from thermal_network import (
    Attitude,
    CircularOrbit,
    Environment,
    Model,
    Surface,
    orbital_loads,
    solve_transient,
    sso_beta_deg,
    sso_inclination,
)


def test_v21_beta_against_inertial_vectors() -> None:
    beta, expected = v21_betas()
    np.testing.assert_allclose(beta, expected, atol=V21_TOL, rtol=0)


def test_sso_inclination_at_7000_km_radius() -> None:
    # FreeFlyer University Guide, J2 example. The solar rates differ slightly.
    assert sso_inclination(7_000_000 - 6_378_137) == pytest.approx(97.87377, abs=0.0003)


def test_ascending_node_sign_and_orbit_phase() -> None:
    # At the March equinox the equatorial Sun points to the x axis.
    for hour, sign in ((6.0, -1), (12.0, 0), (18.0, 1)):
        orbit = CircularOrbit.from_ltan(500e3, ltan_h=hour, solar_longitude_deg=0, phase_deg=25)
        assert orbit.beta_deg == pytest.approx(sign * (180 - sso_inclination(500e3)))
        assert orbit.phase_deg == 25
        assert orbit.altitude == 500e3
    assert sso_beta_deg(90, 10.5, 0) == pytest.approx(-22.5)
    assert sso_beta_deg(90, 13.5, 0) == pytest.approx(22.5)


def test_dawn_dusk_eclipse_season() -> None:
    dawn = [CircularOrbit.from_ltan(500e3, ltan_h=6, solar_longitude_deg=s) for s in (0, 90, 270)]
    assert dawn[0].eclipse_fraction == dawn[1].eclipse_fraction == 0
    assert dawn[2].eclipse_fraction * dawn[2].period / 60 == pytest.approx(22.66, abs=0.005)
    assert sso_beta_deg(97.4, 6, 270) == pytest.approx(-59.16)
    assert sso_beta_deg(97.4, 6, -90) == sso_beta_deg(97.4, 6, 630)
    assert sso_beta_deg(90, 6, 0) == pytest.approx(-90)
    assert sso_beta_deg(90, 18, 180) == pytest.approx(90)


@pytest.mark.parametrize("hour", [-0.01, 24.0, 1030.0, np.inf, np.nan])
def test_invalid_ltan(hour: float) -> None:
    with pytest.raises(ValueError, match="ltan_h"):
        CircularOrbit.from_ltan(500e3, ltan_h=hour, solar_longitude_deg=0)


@pytest.mark.parametrize("altitude", [500, 35_786e3, np.nan, np.inf, 1e200])
def test_unsupported_sso_altitude(altitude: float) -> None:
    with pytest.raises(ValueError, match="altitude"):
        sso_inclination(altitude)


@pytest.mark.parametrize("i", [0.0, 180.0, np.inf, np.nan])
def test_undefined_ascending_node(i: float) -> None:
    with pytest.raises(ValueError, match="inclination"):
        sso_beta_deg(i, 12, 0)


def test_finite_season_and_phase_required() -> None:
    with pytest.raises(ValueError, match="solar_longitude"):
        CircularOrbit.from_ltan(500e3, ltan_h=12, solar_longitude_deg=np.inf)
    with pytest.raises(ValueError, match="phase"):
        CircularOrbit.from_ltan(500e3, ltan_h=12, solar_longitude_deg=90, phase_deg=np.nan)


def test_v22_absorbed_and_emitted_power() -> None:
    actual, expected = v22_powers()
    np.testing.assert_allclose(actual, expected, atol=0, rtol=V22_TOL)


@pytest.mark.parametrize("attitude", [Attitude.nadir(), Attitude.inertial(np.eye(3))])
def test_two_sides_sum_through_eclipse_and_into_transient(attitude: Attitude) -> None:
    """Compare one shared temperature with a separately summed forcing history."""
    from thermal_network import LoadTable

    orbit = CircularOrbit.from_ltan(500e3, ltan_h=10.5, solar_longitude_deg=45)
    env = Environment(1350.0, 237.0, 0.3, source_altitude=30e3)
    front = Surface("front", 0.02, 0.8, 0.7, (1.0, 0.0, 0.0))
    back = Surface("back", 0.02, 0.3, 0.9, (-1.0, 0.0, 0.0))
    faces = [replace(s, node="plate") for s in (front, back)]
    period = orbit.period
    separate = orbital_loads(orbit, [front, back], env, period, max_dt=120, attitude=attitude)
    combined = orbital_loads(orbit, faces, env, period, max_dt=120, attitude=attitude)
    assert combined.names == ("plate",)
    assert np.count_nonzero(np.diff(combined.times) == 0) == 2
    np.testing.assert_array_equal(combined.times, separate.times)
    expected = LoadTable(separate.times, {"plate": separate.values.sum(axis=0)})
    np.testing.assert_allclose(combined.values, expected.values, rtol=1e-13)
    m, ref = Model(), Model()
    for model in (m, ref):
        model.add_node("plate", 80.0, 295.0)
        model.add_boundary("space", 3.0)
    for face in faces:
        face.add_to(m)
    ref.add_radiative_link("plate", "space", 0.02 * (0.7 + 0.9))
    _, T = solve_transient(m, period, period / 180, combined)
    _, target = solve_transient(ref, period, period / 180, expected)
    np.testing.assert_allclose(T, target, atol=1e-10, rtol=0)
