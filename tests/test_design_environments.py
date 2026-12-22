"""Tests for the NASA design environments and the SZA albedo correction (D-017)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from models import V13_TABLE, V13_TOL, orbit_average_sza_correction

from thermal_network import (
    CircularOrbit,
    Environment,
    Surface,
    albedo_view_factor,
    averaging_time,
    design_environments,
    orbital_loads,
)
from thermal_network.design_environments import (
    AVERAGING_TIMES,
    CASES,
    MEANS,
    SOLAR_COLD,
    SOLAR_HOT,
    SOURCE_ALTITUDE,
    TABLES,
    inclination_band,
)
from thermal_network.environment import local_frame, sza_albedo_correction
from thermal_network.orbit import EARTH_RADIUS

NADIR = (0.0, 0.0, -1.0)


# --- V-13: the polynomial reproduces the TM's orbit-average table ------------


@pytest.mark.parametrize(("beta", "expected"), V13_TABLE.items())
def test_v13_orbit_average_sza_correction(beta: float, expected: float) -> None:
    assert abs(orbit_average_sza_correction(beta) - expected) <= V13_TOL


def test_unweighted_average_does_not_reproduce_the_table() -> None:
    """The weight matters: a plain orbit average misses Table 4.2.1-1 by up to 0.04."""
    u = np.linspace(-np.pi / 2, np.pi / 2, 200_001)
    theta = np.degrees(np.arccos(np.cos(u)))  # beta = 0
    assert sza_albedo_correction(theta).mean() - V13_TABLE[0.0] > 0.03


# --- the correction itself ----------------------------------------------------


def test_sza_correction_values_and_clipping() -> None:
    c = sza_albedo_correction([0.0, 65.0, 90.0, 100.0, 120.0, -5.0])
    assert c[0] == 0.0 and c[5] == 0.0
    assert c[2] == pytest.approx(0.314, abs=5e-4)
    assert c[3] == c[2] and c[4] == c[2]  # clipped at 90 deg
    assert 0.0 < c[1] < c[2]


def test_albedo_plus_correction_must_not_exceed_one() -> None:
    with pytest.raises(ValueError, match="SZA correction"):
        Environment(1.0, 1.0, albedo=0.7, source_altitude=0.0, sza_correction=True)
    Environment(1.0, 1.0, albedo=0.7, source_altitude=0.0)  # fine without the correction


def test_all_tabulated_albedos_allow_the_correction() -> None:
    top = float(sza_albedo_correction(90.0)[0])
    for band in TABLES.values():
        for pairs in band.values():
            assert all(a + top <= 1.0 for a, _ in pairs)


def test_sza_correction_in_the_load_table() -> None:
    """Albedo load per row = alpha * (a0 + c(theta_ss)) * S * A * F_a."""
    orbit = CircularOrbit(altitude=500e3, beta_deg=40.0)
    surf = Surface("p", area=0.5, absorptivity=0.8, emissivity=0.8, normal=NADIR)

    def env(a: float) -> Environment:
        return Environment(1300.0, 0.0, albedo=a, source_altitude=30e3, sza_correction=a > 0)

    on = orbital_loads(orbit, [surf], env(0.2), orbit.period)
    off = orbital_loads(orbit, [surf], env(0.0), orbit.period)
    q = on.values[0] - off.values[0]
    s = np.einsum("kij,i->kj", local_frame(orbit, on.times), orbit.sun_direction())
    H = orbit.radius / (EARTH_RADIUS + 30e3)
    F_a = albedo_view_factor(s, np.array([NADIR]), H)[:, 0]
    a = 0.2 + sza_albedo_correction(np.degrees(np.arccos(np.clip(s[:, 2], -1.0, 1.0))))
    np.testing.assert_allclose(q, 0.8 * a * 1300.0 * 0.5 * F_a, rtol=1e-12, atol=1e-9)


# --- source sphere -------------------------------------------------------------


def test_source_sphere_scales_full_view_ir_by_radius_squared() -> None:
    """A nadir plate sees the whole cap: q F_E = q (R_s / r)^2, so a 30 km
    source gives ((R_E + 30 km) / R_E)^2 = 1 / 0.9906 more IR at any altitude.
    (The TM's own estimate (R_E + A)^2 / (R_E + 30 km + A)^2 is an approximation.)"""
    for altitude in (300e3, 800e3):
        orbit = CircularOrbit(altitude=altitude, beta_deg=0.0)
        surf = Surface("p", area=1.0, absorptivity=1.0, emissivity=1.0, normal=NADIR)
        ir = {
            h: orbital_loads(
                orbit, [surf], Environment(0.0, 250.0, 0.0, source_altitude=h), orbit.period
            ).values[0][0]
            for h in (0.0, 30e3)
        }
        R_s = EARTH_RADIUS + 30e3
        assert ir[30e3] == pytest.approx(250.0 * (R_s / orbit.radius) ** 2, rel=1e-12)
        assert ir[0.0] / ir[30e3] == pytest.approx((EARTH_RADIUS / R_s) ** 2, rel=1e-12)


def test_albedo_vanishes_before_eclipse_entry_with_a_30_km_source() -> None:
    """The last sunlit point of the source sphere drops below the horizon at
    angle(r, s) = 90 deg + arccos(R_s / r), before the shadow cylinder of
    radius R_E is entered at 90 deg + arccos(R_E / r)."""
    orbit = CircularOrbit(altitude=400e3, beta_deg=0.0)
    entry = orbit.eclipse_intervals(orbit.period)[0][0]
    u_zero = math.pi / 2 + math.acos((EARTH_RADIUS + 30e3) / orbit.radius)
    t_zero = u_zero / (2 * math.pi) * orbit.period
    assert t_zero < entry
    t = np.array([t_zero - 20.0, t_zero + 1.0, 0.5 * (t_zero + entry), entry - 1e-3])
    s = np.einsum("kij,i->kj", local_frame(orbit, t), orbit.sun_direction())
    F = albedo_view_factor(s, np.array([NADIR]), orbit.radius / (EARTH_RADIUS + 30e3))[:, 0]
    assert F[0] > 0.0
    assert np.all(F[1:] == 0.0)


def test_orbit_below_the_source_sphere_is_rejected() -> None:
    orbit = CircularOrbit(altitude=100e3, beta_deg=0.0)
    surf = Surface("p", area=1.0, absorptivity=1.0, emissivity=1.0, normal=NADIR)
    with pytest.raises(ValueError, match="above the source sphere"):
        orbital_loads(orbit, [surf], Environment(1.0, 1.0, 0.1, source_altitude=110e3), 100.0)


# --- the tables ----------------------------------------------------------------


def test_table_shape_and_ranges() -> None:
    assert set(TABLES) == {"low", "medium", "high"}
    for band in TABLES.values():
        assert set(band) == set(CASES)
        for pairs in band.values():
            assert len(pairs) == len(AVERAGING_TIMES)
            assert all(0.0 < a < 1.0 and 100 <= olr <= 350 for a, olr in pairs)


def test_extreme_columns_are_ordered() -> None:
    """Within a band and averaging time: min albedo <= max albedo, min OLR <= max OLR."""
    for band in TABLES.values():
        for k in range(len(AVERAGING_TIMES)):
            assert band["cold_albedo"][k][0] <= band["hot_albedo"][k][0]
            assert band["cold_olr"][k][1] <= band["hot_olr"][k][1]


@pytest.mark.parametrize(
    ("band", "case", "seconds", "pair"),
    [
        ("high", "cold_olr", 16.0, (0.40, 108)),  # unreadable in the PDF text layer
        ("low", "hot_olr", 1800.0, (0.17, 297)),
        ("medium", "cold_olr", 5400.0, (0.30, 200)),
        ("high", "hot_olr", 86400.0, (0.20, 217)),
    ],
)
def test_spot_cells(band: str, case: str, seconds: float, pair: tuple[float, int]) -> None:
    assert TABLES[band][case][AVERAGING_TIMES.index(seconds)] == pair


def test_means() -> None:
    assert MEANS == {"low": (0.18, 246), "medium": (0.22, 234), "high": (0.23, 211)}


def test_solar_flux_from_kopp_and_lean_with_tm_ratios() -> None:
    assert SOLAR_HOT == pytest.approx(1407.6, abs=0.05)
    assert SOLAR_COLD == pytest.approx(1316.0, abs=0.05)


@pytest.mark.parametrize(
    ("inclination", "band"),
    [
        (0.0, "low"),
        (30.0, "low"),
        (30.1, "medium"),
        (60.0, "medium"),
        (98.0, "high"),
        (150.0, "low"),
    ],
)
def test_inclination_band(inclination: float, band: str) -> None:
    assert inclination_band(inclination) == band


@pytest.mark.parametrize(
    ("tau", "conservative", "stem"),
    [(10.0, 16.0, 16.0), (400.0, 128.0, 896.0), (896.0, 896.0, 896.0), (1e6, 86400.0, 86400.0)],
)
def test_averaging_time_rules(tau: float, conservative: float, stem: float) -> None:
    assert averaging_time(tau) == conservative
    assert averaging_time(tau, rule="stem") == stem


def test_design_environments() -> None:
    envs = design_environments(inclination_deg=51.6, averaging_time_s=5400.0)
    assert tuple(envs) == CASES
    k = AVERAGING_TIMES.index(5400.0)
    for case, env in envs.items():
        a, olr = TABLES["medium"][case][k]
        assert (env.albedo, env.earth_ir) == (a, olr)
        assert env.solar_flux == (SOLAR_COLD if case.startswith("cold") else SOLAR_HOT)
        assert env.source_altitude == SOURCE_ALTITUDE and env.sza_correction


def test_bad_inputs() -> None:
    with pytest.raises(ValueError, match="averaging time"):
        design_environments(0.0, 600.0)
    with pytest.raises(ValueError, match="inclination"):
        inclination_band(-1.0)
    with pytest.raises(ValueError, match="tau"):
        averaging_time(0.0)
    with pytest.raises(ValueError, match="rule"):
        averaging_time(10.0, rule="other")  # type: ignore[arg-type]


# --- second reading of the TM tables ---------------------------------------------

SECOND_READING = {
    "low": """
        0.06/273  0.13/225  0.40/150  0.43/182  0.30/298  0.22/331
        0.06/273  0.13/226  0.38/154  0.42/181  0.29/295  0.22/326
        0.07/265  0.14/227  0.33/173  0.37/219  0.28/291  0.22/318
        0.08/261  0.14/228  0.30/188  0.33/219  0.26/284  0.17/297
        0.11/258  0.14/228  0.25/206  0.28/237  0.24/275  0.20/285
        0.14/245  0.16/232  0.19/224  0.23/248  0.21/264  0.19/269
        0.16/240  0.16/235  0.18/230  0.22/251  0.20/260  0.19/262
    """,
    "medium": """
        0.06/273  0.15/213  0.40/151  0.48/180  0.31/267  0.21/332
        0.06/273  0.15/213  0.38/155  0.47/180  0.30/265  0.22/331
        0.08/262  0.17/217  0.34/163  0.36/192  0.28/258  0.22/297
        0.12/246  0.18/217  0.27/176  0.34/205  0.28/261  0.21/282
        0.16/239  0.19/218  0.30/200  0.31/204  0.26/257  0.22/274
        0.18/238  0.19/221  0.31/207  0.31/212  0.24/248  0.21/249
        0.19/233  0.20/223  0.25/210  0.28/224  0.24/247  0.21/245
    """,
    "high": """
        0.06/273  0.16/212  0.40/108  0.50/180  0.32/263  0.22/332
        0.06/273  0.16/212  0.38/111  0.49/184  0.31/262  0.22/331
        0.09/264  0.17/218  0.33/148  0.35/202  0.28/259  0.20/294
        0.13/246  0.18/218  0.31/175  0.33/204  0.27/260  0.20/284
        0.16/231  0.19/218  0.26/193  0.28/214  0.26/244  0.22/250
        0.18/231  0.20/224  0.27/202  0.27/218  0.24/233  0.22/221
        0.18/231  0.20/224  0.24/205  0.24/224  0.23/232  0.20/217
    """,
}
"""Tables 4.2.3-1 to -3 again, read from the text layer of the PDF instead of
the page images: one row per averaging time, one albedo/OLR pair per case.
Exception: the text layer has "10S" for the 108 W/m^2 of the high band (16 s,
minimum OLR), which was read again from an enlarged page image."""


@pytest.mark.parametrize("band", TABLES)
def test_two_readings_of_the_tm_tables_agree(band: str) -> None:
    """A wrong digit in one pair shifts a design case without any other sign."""
    lines = SECOND_READING[band].split("\n")[1:-1]
    assert len(lines) == len(AVERAGING_TIMES)
    for k, line in enumerate(lines):
        pairs = [tuple(float(x) for x in cell.split("/")) for cell in line.split()]
        assert pairs == [TABLES[band][case][k] for case in CASES], (band, AVERAGING_TIMES[k])
