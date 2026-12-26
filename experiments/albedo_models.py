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
      python experiments/albedo_models.py --social FILE.png
The second form draws table 2 at beta = 60 deg as a 1080 x 1350 px (4:5)
bar chart for phone screens (needs the ``plot`` extra).
"""

from __future__ import annotations

import sys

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
    header = [
        "theta_ss",
        "nadir",
        "error",
        "side, facing Sun",
        "error",
        "side, back to Sun",
        "error",
    ]
    print("| " + " | ".join(header) + " |")
    print("|---|---|---|---|---|---|---|")
    for i, t in enumerate(np.degrees(th)):
        cells = " | ".join(f"{exact[i, j]:.4f} | {error[i, j]:+.1f} %" for j in range(3))
        print(f"| {t:.0f}° | {cells} |")


def sun_local(orbit: CircularOrbit) -> NDArray[np.float64]:
    t = np.linspace(0.0, orbit.period, SAMPLES_PER_ORBIT, endpoint=False)
    return np.asarray(np.einsum("kij,i->kj", local_frame(orbit, t), orbit.sun_direction()))


def face_errors(beta: float) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Mean error and worst instant (both in %) per face of ``FACES``, and the
    exact orbit-average ratio +normal / -normal, at ``beta`` in degrees."""
    normals = np.array(list(FACES.values()))
    s = sun_local(CircularOrbit(altitude=ALTITUDE, beta_deg=beta))
    exact = albedo_view_factor(s, normals, H)
    simple = albedo_view_factor(s, normals, H, model="simple")
    mean_error = 100.0 * (simple.mean(axis=0) / exact.mean(axis=0) - 1.0)
    worst = 100.0 * np.abs(simple - exact).max(axis=0) / exact.max(axis=0)
    return mean_error, worst, float(exact[:, 3].mean() / exact[:, 4].mean())


def orbit_averages() -> None:
    print("| Face | beta | Mean error | Worst instant |")
    print("|---|---|---|---|")
    ratios = {}
    for beta in (0.0, 60.0):
        mean_error, worst, ratios[beta] = face_errors(beta)
        for j, name in enumerate(FACES):
            print(f"| {name} | {beta:.0f}° | {mean_error[j]:+.1f} % | {worst[j]:.1f} % |")
    print()
    for beta, ratio in ratios.items():
        print(f"Exact orbit-average albedo, +normal / -normal, beta = {beta:.0f} deg: {ratio:.3f}")


def sza_correction_placement() -> None:
    a0 = 0.30
    names = ["nadir", "ram", "+normal (Sun side)", "-normal (shade side)"]
    normals = np.array([FACES[n] for n in names])
    print("| beta | " + " | ".join(names) + " |")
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


def social(path: str) -> None:
    """Table 2 at beta = 60 deg for a phone screen: 1080 x 1350 px (4:5)."""
    import matplotlib.pyplot as plt

    beta = 60.0
    mean_error, _, ratio = face_errors(beta)
    labels = {
        "nadir": "Earth-facing (nadir)",
        "ram": "Flight direction (ram)",
        "wake": "Trailing (wake)",
        "+normal (Sun side)": "Orbit-normal, Sun side",
        "-normal (shade side)": "Orbit-normal, shade side",
    }
    text, muted = "#191919", "#555555"
    low, high = "#257de0", "#ec4647"  # shortcut too low / too high
    y = np.arange(len(FACES))[::-1].astype(float)

    fig = plt.figure(figsize=(7.2, 9.0), dpi=150)
    ax = fig.add_axes((0.06, 0.19, 0.88, 0.56))
    x_min, x_max = -30.0, 36.0
    colors = [high if e > 0 else low for e in mean_error]
    ax.barh(y, mean_error, height=0.42, color=colors, zorder=2)
    for yi, e, name in zip(y, mean_error, FACES, strict=True):
        ax.text(x_min, yi + 0.36, labels[name], fontsize=15, color=text, va="bottom", zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})  # fmt: skip
        ha, dx = ("left", 0.8) if e > 0 else ("right", -0.8)
        value = f"{e:+.1f} %".replace("-", "\u2212")
        ax.text(e + dx, yi, value, ha=ha, va="center", fontsize=16, color=text, weight="bold")
    ax.axvline(0.0, color=text, lw=1.2, zorder=3)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.6, len(FACES) - 0.05)
    ax.set_yticks([])
    ticks = (-20, -10, 0, 10, 20, 30)
    ax.set_xticks(ticks, [f"{t:+d} %".replace("-", "\u2212") if t else "0" for t in ticks])
    ax.tick_params(axis="x", labelsize=12, colors=muted, length=0, pad=6)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.text(0.06, 0.125, "← shortcut too low", color=low, fontsize=13)
    fig.text(0.94, 0.125, "shortcut too high →", color=high, fontsize=13, ha="right")

    fig.text(0.06, 0.94, "The albedo shortcut on five faces", fontsize=22, weight="bold",
             color=text)  # fmt: skip
    fig.text(0.06, 0.895, f"Orbit-average error vs the full integral, 400 km, β = {beta:.0f}°",
             fontsize=14, color=text)  # fmt: skip
    fig.text(0.06, 0.80, f"The Sun-side face gets {ratio:.2f}× the albedo load of the\n"
             "shade-side face. The shortcut gives both the same.",
             fontsize=14, color=text, linespacing=1.3)  # fmt: skip
    fig.text(0.06, 0.085, "Shortcut: Earth view factor × cos(Sun angle below the spacecraft).",
             fontsize=11, color=muted)  # fmt: skip
    fig.text(0.06, 0.06, "Full integral: Lambertian Earth, uniform albedo, terminator included.",
             fontsize=11, color=muted)  # fmt: skip
    fig.text(0.06, 0.035, "experiments/albedo_models.py (decision D-016)", fontsize=11,
             color=muted)  # fmt: skip
    fig.text(0.06, 0.01, "github.com/parlatirsemih-cmd/thermal-network", fontsize=11,
             color=muted)  # fmt: skip
    fig.savefig(path, dpi=150)
    print(f"wrote {path}; errors " + ", ".join(f"{e:+.1f} %" for e in mean_error)
          + f"; ratio {ratio:.3f}")  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--social":
        social(sys.argv[2])
        raise SystemExit
    theta_sweep()
    print()
    orbit_averages()
    print()
    sza_correction_placement()
