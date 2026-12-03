"""Numbers quoted in the theory notes 04 (orbit, eclipse, attitude) and 05
(environmental loads), computed with the package.

    python experiments/orbit_notes.py

Optical properties: Kauder, NASA/TP-2005-212792 (Tables 4.4 and 4.7, normal
emittance), as in examples/cubesat_3u_data.py.
"""

from __future__ import annotations

import math

import numpy as np

from thermal_network import SIGMA, CircularOrbit, design_environments, earth_view_factor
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


def main() -> None:
    print("## Note 04, table 4.1: circular orbits\n")
    print("| Altitude | Period | Critical β | Longest eclipse (β = 0) |")
    print("|---|---|---|---|")
    for h_km in (400, 600, 800):
        o = CircularOrbit(h_km * 1e3, 0.0)
        print(
            f"| {h_km} km | {o.period / 60:.1f} min | {o.beta_critical_deg:.1f}° "
            f"| {eclipse_minutes(h_km * 1e3, 0.0):.1f} min ({o.eclipse_fraction:.1%}) |"
        )

    print("\n## Note 04, table 4.2: eclipse duration at 400 km\n")
    print("| β | Eclipse | Fraction of the orbit |")
    print("|---|---|---|")
    for beta in (0.0, 30.0, 50.0, 60.0, 65.0, 69.0, 70.0, 71.0):
        o = CircularOrbit(400e3, beta)
        print(
            f"| {beta:.0f}° | {eclipse_minutes(400e3, beta):.1f} min | {o.eclipse_fraction:.1%} |"
        )
    print(f"\nβ_max for i = 51.6°: 51.6 + 23.44 = {51.6 + 23.44:.1f}°")

    print("\n## Note 05: direct solar flux\n")
    print(f"mean {SOLAR_MEAN} W/m^2, hot {SOLAR_HOT:.1f} W/m^2, cold {SOLAR_COLD:.1f} W/m^2")

    print("\n## Note 05, table 5.1: radiative equilibrium of a sun-facing plate\n")
    print("Front facing the Sun, back insulated: alpha S = eps sigma T^4, S = mean.")
    print("| Coating | α | ε_n | α/ε | T |")
    print("|---|---|---|---|---|")
    coatings = (
        ("Solar cell (TRW)", 0.86, 0.82),
        ("Clear anodize", 0.43, 0.67),
        ("Black anodize", 0.73, 0.86),
    )
    for name, a, e in coatings:
        T = (a * SOLAR_MEAN / (e * SIGMA)) ** 0.25
        print(f"| {name} | {a} | {e} | {a / e:.2f} | {T:.0f} K ({T - 273.15:.0f} °C) |")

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

    print("\n## Note 05, table 5.2: design environments, medium inclination band\n")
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

    print("\n## Note 05: SZA albedo correction c(θ_ss)\n")
    angles = (0.0, 30.0, 60.0, 90.0)
    print(
        ", ".join(
            f"c({a:.0f}°) = {c:.3f}"
            for a, c in zip(angles, sza_albedo_correction(angles), strict=True)
        )
    )


if __name__ == "__main__":
    main()
