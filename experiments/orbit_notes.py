"""Numbers quoted in the theory notes 04 (orbit, eclipse, attitude) and 05
(environmental loads), computed with the package.

    python experiments/orbit_notes.py

Optical properties: Kauder, NASA/TP-2005-212792 (Tables 4.4 and 4.7, normal
emittance), as in examples/cubesat_3u_data.py.
"""

from __future__ import annotations

import math

import numpy as np

from thermal_network import (
    SIGMA,
    CircularOrbit,
    albedo_view_factor,
    design_environments,
    earth_view_factor,
    hemispherical_emissivity,
    sso_beta_deg,
    sso_inclination,
)
from thermal_network.design_environments import (
    CASES,
    MEANS,
    SOLAR_COLD,
    SOLAR_HOT,
    SOLAR_MEAN,
    SOURCE_ALTITUDE,
    inclination_band,
)
from thermal_network.environment import sza_albedo_correction
from thermal_network.orbit import EARTH_RADIUS


def eclipse_minutes(altitude: float, beta: float) -> float:
    o = CircularOrbit(altitude, beta)
    return o.eclipse_fraction * o.period / 60.0


def sso_beta_over_year(inclination_deg: float, ltan_h: float) -> np.ndarray:
    """Sample a circular year every 0.1 degree of solar longitude."""
    return np.array([sso_beta_deg(inclination_deg, ltan_h, k / 10) for k in range(3600)])


def main() -> None:
    print("## Note 04, table 4.1: circular orbits\n")
    print("| Altitude | Period | Critical beta | Longest eclipse (beta = 0) |")
    print("|---|---|---|---|")
    for h_km in (400, 600, 800):
        o = CircularOrbit(h_km * 1e3, 0.0)
        print(
            f"| {h_km} km | {o.period / 60:.1f} min | {o.beta_critical_deg:.1f}° "
            f"| {eclipse_minutes(h_km * 1e3, 0.0):.1f} min ({o.eclipse_fraction:.1%}) |"
        )

    print("\n## Note 04, table 4.3: eclipse duration at 400 km\n")
    print("| beta | Eclipse | Fraction of the orbit |")
    print("|---|---|---|")
    for beta in (0.0, 30.0, 50.0, 60.0, 65.0, 69.0, 70.0, 71.0):
        o = CircularOrbit(400e3, beta)
        print(
            f"| {beta:.0f}° | {eclipse_minutes(400e3, beta):.1f} min | {o.eclipse_fraction:.1%} |"
        )
    for i in (51.6, 97.4):
        i_folded = min(i, 180.0 - i)
        bound = min(90.0, i_folded + 23.44)
        print(f"beta bound for i = {i}°: min(90°, {i_folded:.1f}° + 23.44°) = {bound:.1f}°")

    print("\n## Note 04, table 4.2: beta of a sun-synchronous orbit over a year\n")
    print("i = 97.4°; Earth's orbit circular; the orbit plane follows the mean Sun.")
    print("| LTAN | beta over a year | Swing |")
    print("|---|---|---|")
    for ltan in (12.0, 10.5, 6.0):
        b = sso_beta_over_year(97.4, ltan)
        print(f"| {ltan:05.2f} h | {b.min():.1f}° … {b.max():.1f}° | {b.max() - b.min():.1f}° |")
    print("\nDawn–dusk SSO, inclination from J2 at each altitude:")
    print("| Altitude | SSO inclination | Smallest |beta| | Critical beta |")
    print("|---|---|---|---|")
    for h_km in (400, 500, 800, 1200, 1400):
        i_sso = sso_inclination(h_km * 1e3)
        b_min = float(np.abs(sso_beta_over_year(i_sso, 6.0)).min())
        b_crit = CircularOrbit(h_km * 1e3, 0.0).beta_critical_deg
        print(f"| {h_km} km | {i_sso:.1f}° | {b_min:.1f}° | {b_crit:.1f}° |")
    lo, hi = 400e3, 2000e3  # eclipse season while smallest |β| < critical β
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        b_min = float(np.abs(sso_beta_over_year(sso_inclination(mid), 6.0)).min())
        lo, hi = (mid, hi) if b_min < CircularOrbit(mid, 0.0).beta_critical_deg else (lo, mid)
    print(f"Dawn–dusk SSO has an eclipse season up to about {lo / 1e3:.0f} km")

    print("\n## Note 05: direct solar flux\n")
    print(f"mean {SOLAR_MEAN} W/m^2, hot {SOLAR_HOT:.1f} W/m^2, cold {SOLAR_COLD:.1f} W/m^2")

    print("\n## Note 05, table 5.1: radiative equilibrium of a sun-facing plate\n")
    print("Front facing the Sun, back insulated: alpha S = eps sigma T^4, S = mean.")
    print("| Coating | alpha | eps normal | eps | alpha/eps | T |")
    print("|---|---|---|---|---|---|")
    coatings = (
        ("TRW solar cell", 0.86, 0.82),
        ("Black anodize with sealer, 1.5 mils", 0.73, 0.86),
        ("Clear anodize, Type 2 Class 1", 0.43, 0.67),
    )
    for name, a, normal in coatings:
        e = hemispherical_emissivity(normal)
        T = (a * SOLAR_MEAN / (e * SIGMA)) ** 0.25
        celsius = T - 273.15
        print(f"| {name} | {a} | {normal} | {e:.3f} | {a / e:.2f} | {T:.0f} K ({celsius:.0f} °C) |")

    print("\n## Note 05: hemispherical over normal emissivity\n")
    for metal, normals in ((False, (0.5, 0.6, 0.8, 0.92, 0.99)), (True, (0.03, 0.14, 0.3))):
        ratios = [hemispherical_emissivity(e, metal=metal) / e for e in normals]
        text = ", ".join(f"{e:g}: {r:.3f}" for e, r in zip(normals, ratios, strict=True))
        print(f"{'metal' if metal else 'non-metal'} {text}")

    print("\n## Note 05: Earth view factor at 400 km\n")
    for label, R in (
        ("surface", EARTH_RADIUS),
        ("30 km source sphere", EARTH_RADIUS + SOURCE_ALTITUDE),
    ):
        H = (EARTH_RADIUS + 400e3) / R
        fe = earth_view_factor(np.radians([0.0, 90.0, 180.0]), H)
        print(
            f"{label}: H = {H:.4f}; F_E nadir {fe[0]:.3f}, side {fe[1]:.3f}, zenith {fe[2]:.3f}; "
            f"half-angle of the Earth {math.degrees(math.asin(1 / H)):.1f}°"
        )

    print("\n## Note 05: simple vs exact albedo factor, nadir face, Sun overhead\n")
    print("Spherical Earth of radius R_E (no source sphere), as in R-01b.")
    up, down = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
    for h_km in (400, 1000, 3500):
        H = (EARTH_RADIUS + h_km * 1e3) / EARTH_RADIUS
        exact = float(albedo_view_factor(up, down, H)[0, 0])
        simple = float(albedo_view_factor(up, down, H, model="simple")[0, 0])
        excess = simple / exact - 1
        print(f"{h_km} km: exact {exact:.4f}, simple {simple:.4f}, simple too high by {excess:.1%}")

    print("\n## Note 05, table 5.3: design environments, medium inclination band\n")
    print("| Case | 128 s: albedo, OLR | 5400 s: albedo, OLR |")
    print("|---|---|---|")
    short, orbit_avg = design_environments(51.6, 128.0), design_environments(51.6, 5400.0)
    for case in CASES:
        a, b = short[case], orbit_avg[case]
        print(
            f"| {case} | {a.albedo:.2f}, {a.earth_ir:.0f} W/m^2 "
            f"| {b.albedo:.2f}, {b.earth_ir:.0f} W/m^2 |"
        )
    albedo_mean, olr_mean = MEANS[inclination_band(51.6)]
    print(f"\nMeans of the band: albedo {albedo_mean}, OLR {olr_mean} W/m^2")

    print("\n## Note 05: SZA albedo correction c(theta_ss)\n")
    angles = (0.0, 30.0, 60.0, 90.0)
    print(
        ", ".join(
            f"c({a:.0f}°) = {c:.3f}"
            for a, c in zip(angles, sza_albedo_correction(angles), strict=True)
        )
    )


if __name__ == "__main__":
    main()
