"""Simple vs exact albedo factor on flat surfaces (D-016).

Exact: integral over the visible cap of a Lambertian, uniform-albedo Earth
(``albedo_view_factor(..., model="exact")``, checked in V-12).
Simple: F_E(gamma) * max(0, cos theta_ss), which ignores which way a tilted
surface faces.

Prints two tables for a 400 km orbit:

1. F_a against the Sun angle theta_ss (Sun in the ram-zenith plane) for a
   nadir plate and for sideways plates facing towards and away from the Sun;
   errors in % of the face's own peak exact F_a.
2. Orbit averages for five faces at beta = 0 and 60 deg: mean error
   (simple / exact - 1) and the worst instantaneous error (% of the face's
   peak exact F_a), plus the ratio of the two orbit-normal faces.
3. Where the SZA albedo correction of D-017 is evaluated (a0 = 0.30, source
   sphere at 30 km): once per row at the sub-satellite point (as implemented)
   or at every ground point inside the integral; ratio of the orbit-average
   albedo loads, per row / per ground point.

Run:  python experiments/albedo_models.py
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from thermal_network import CircularOrbit, albedo_view_factor
from thermal_network.environment import _cap_points, local_frame, sza_albedo_correction
from thermal_network.orbit import EARTH_RADIUS

ALTITUDE = 400e3
H = (EARTH_RADIUS + ALTITUDE) / EARTH_RADIUS
FACES = {
    "nadir": (0.0, 0.0, -1.0),
    "ram": (1.0, 0.0, 0.0),
    "wake": (-1.0, 0.0, 0.0),
    "+normal (Sun side)": (0.0, 1.0, 0.0),
    "-normal (shade side)": (0.0, -1.0, 0.0),
}
SAMPLES_PER_ORBIT = 720


def theta_sweep() -> None:
    th = np.radians(np.arange(0.0, 111.0, 10.0))
    sun = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)  # towards ram
    normals = np.array([FACES["nadir"], FACES["ram"], FACES["wake"]])
    exact = albedo_view_factor(sun, normals, H)
    simple = albedo_view_factor(sun, normals, H, model="simple")
    error = 100.0 * (simple - exact) / exact.max(axis=0)
    header = ["θ_ss", "nadir", "error", "side, facing Sun", "error", "side, back to Sun", "error"]
    print("| " + " | ".join(header) + " |")
    print("|---|---|---|---|---|---|---|")
    for i, t in enumerate(np.degrees(th)):
        cells = " | ".join(f"{exact[i, j]:.4f} | {error[i, j]:+.1f} %" for j in range(3))
        print(f"| {t:.0f}° | {cells} |")


def sun_local(orbit: CircularOrbit) -> NDArray[np.float64]:
    t = np.linspace(0.0, orbit.period, SAMPLES_PER_ORBIT, endpoint=False)
    return np.asarray(np.einsum("kij,i->kj", local_frame(orbit, t), orbit.sun_direction()))


def orbit_averages() -> None:
    normals = np.array(list(FACES.values()))
    print("| Face | β | Mean error | Worst instant |")
    print("|---|---|---|---|")
    ratios = {}
    for beta in (0.0, 60.0):
        s = sun_local(CircularOrbit(altitude=ALTITUDE, beta_deg=beta))
        exact = albedo_view_factor(s, normals, H)
        simple = albedo_view_factor(s, normals, H, model="simple")
        mean_error = 100.0 * (simple.mean(axis=0) / exact.mean(axis=0) - 1.0)
        worst = 100.0 * np.abs(simple - exact).max(axis=0) / exact.max(axis=0)
        for j, name in enumerate(FACES):
            print(f"| {name} | {beta:.0f}° | {mean_error[j]:+.1f} % | {worst[j]:.1f} % |")
        ratios[beta] = exact[:, 3].mean() / exact[:, 4].mean()
    print()
    for beta, ratio in ratios.items():
        print(f"Exact orbit-average albedo, +normal / -normal, beta = {beta:.0f} deg: {ratio:.3f}")


def sza_correction_placement() -> None:
    a0 = 0.30
    names = ["nadir", "ram", "+normal (Sun side)", "-normal (shade side)"]
    normals = np.array([FACES[n] for n in names])
    print("| β | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for beta in (0.0, 60.0):
        orbit = CircularOrbit(altitude=ALTITUDE, beta_deg=beta)
        s = sun_local(orbit)
        P, d_hat, weight = _cap_points(orbit.radius / (EARTH_RADIUS + 30e3))
        mu = s @ P.T  # cos of the local solar zenith angle at each ground point
        lit = np.clip(mu, 0.0, None)
        a_point = a0 + sza_albedo_correction(np.degrees(np.arccos(np.clip(mu, -1.0, 1.0))))
        a_row = a0 + sza_albedo_correction(np.degrees(np.arccos(np.clip(s[:, 2], -1.0, 1.0))))
        cells = []
        for n in normals:
            geometry = np.clip(d_hat @ n, 0.0, None) * weight
            per_row = (lit @ geometry) * a_row
            per_point = (lit * a_point) @ geometry
            cells.append(f"{per_row.mean() / per_point.mean():.3f}")
        print(f"| {beta:.0f}° | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    theta_sweep()
    print()
    orbit_averages()
    print()
    sza_correction_placement()
