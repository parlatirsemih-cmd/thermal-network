"""Tests for the circular orbit geometry and the cylindrical shadow (D-014)."""

import math

import numpy as np
import pytest
from models import V09_ALTITUDES, V09_BETAS, V09_SAMPLES, V09_TOL

from thermal_network import CircularOrbit
from thermal_network.orbit import EARTH_MU, EARTH_RADIUS


def test_period_follows_kepler() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    r = EARTH_RADIUS + 400e3
    assert orbit.period == pytest.approx(2 * math.pi * math.sqrt(r**3 / EARTH_MU), rel=1e-15)
    assert orbit.period / 60 == pytest.approx(92.56, abs=0.01)  # minutes


def test_sun_direction_makes_beta_with_the_orbit_plane() -> None:
    orbit = CircularOrbit(altitude=500e3, beta_deg=35.0)
    s = orbit.sun_direction()
    assert np.linalg.norm(s) == pytest.approx(1.0)
    assert math.degrees(math.asin(s[2])) == pytest.approx(35.0)


@pytest.mark.parametrize("altitude", V09_ALTITUDES)
@pytest.mark.parametrize("beta", V09_BETAS)
def test_v09_eclipse_fraction_matches_vector_geometry(altitude: float, beta: float) -> None:
    """V-09. The closed form (Gilmore) agrees with the direct cylinder test."""
    orbit = CircularOrbit(altitude=altitude, beta_deg=beta)
    t = np.linspace(0.0, orbit.period, V09_SAMPLES + 1)[:-1]
    sampled = orbit.in_shadow(t).mean()
    assert sampled == pytest.approx(orbit.eclipse_fraction, abs=V09_TOL)


def test_negative_beta_mirrors_positive() -> None:
    a = CircularOrbit(altitude=500e3, beta_deg=40.0)
    b = CircularOrbit(altitude=500e3, beta_deg=-40.0)
    assert a.eclipse_fraction == pytest.approx(b.eclipse_fraction, rel=1e-15)


def test_no_eclipse_above_critical_beta() -> None:
    orbit = CircularOrbit(altitude=800e3, beta_deg=0.0)
    beta_star = orbit.beta_critical_deg
    assert beta_star == pytest.approx(math.degrees(math.asin(EARTH_RADIUS / orbit.radius)))
    assert CircularOrbit(800e3, beta_star - 0.1).eclipse_fraction > 0.0
    assert CircularOrbit(800e3, beta_star + 0.1).eclipse_fraction == 0.0
    assert CircularOrbit(800e3, beta_star + 0.1).eclipse_intervals(1e5) == []


def test_eclipse_is_centred_on_orbit_midnight() -> None:
    orbit = CircularOrbit(altitude=400e3, beta_deg=20.0)
    (entry, exit_), *_ = orbit.eclipse_intervals(orbit.period)
    assert 0.5 * (entry + exit_) == pytest.approx(orbit.period / 2, rel=1e-12)
    assert (exit_ - entry) / orbit.period == pytest.approx(orbit.eclipse_fraction, rel=1e-12)


@pytest.mark.parametrize("phase", [0.0, 170.0, 185.0, 300.0])
def test_eclipse_intervals_match_shadow_samples(phase: float) -> None:
    """Intervals over several orbits, including an eclipse in progress at t = 0."""
    orbit = CircularOrbit(altitude=600e3, beta_deg=25.0, phase_deg=phase)
    t_end = 3.3 * orbit.period
    intervals = orbit.eclipse_intervals(t_end)
    t = np.linspace(0.0, t_end, 400_001)
    from_intervals = np.zeros(t.size, dtype=bool)
    for entry, exit_ in intervals:
        from_intervals |= (t > entry) & (t < exit_)
    disagree = from_intervals != orbit.in_shadow(t)
    # Only samples within one sampling step of an entry/exit may disagree.
    assert disagree.sum() <= 2 * len(intervals)
    assert all(0.0 <= a < b <= t_end for a, b in intervals)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"altitude": 0.0, "beta_deg": 0.0},
        {"altitude": -1.0, "beta_deg": 0.0},
        {"altitude": 400e3, "beta_deg": 91.0},
        {"altitude": 400e3, "beta_deg": math.nan},
        {"altitude": 400e3, "beta_deg": 0.0, "phase_deg": math.inf},
    ],
)
def test_bad_orbits_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        CircularOrbit(**kwargs)


@pytest.mark.parametrize("altitude", [400.0, 99_999.999, math.inf, math.nan])
def test_orbit_guards_against_kilometre_inputs(altitude: float) -> None:
    with pytest.raises(ValueError, match="altitude is in metres.*400e3"):
        CircularOrbit(altitude, 0.0)


def test_minimum_supported_orbit() -> None:
    assert CircularOrbit(100_000.0, 0.0).altitude == 100_000.0
