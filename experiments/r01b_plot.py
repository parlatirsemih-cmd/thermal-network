"""Plot of R-01b: exact albedo factor against Bannister, NASA TN D-2750, Fig. 18.

One side of a flat plate tilted 30 deg from nadir; albedo factor versus
altitude for Sun zenith angles theta_s = 0, 60, 90 deg and plate azimuths
phi_c = 0, 90, 180 deg (0 = tilted towards the Sun). Lines: our exact model
(cap integral, D-016). Markers: the 46 readings of the figure kept in
tests/models.py (R01B_SOLID; how they were read: bannister_fig18.py). Grey:
the simple model F_E cos(theta_s), which has no azimuth effect and is zero at
theta_s = 90 deg.

Needs matplotlib (optional extra: pip install -e ".[plot]"). From the
repository root:

    python experiments/r01b_plot.py docs/images/r01b_bannister.png

The same figure laid out for a phone screen (1080 x 1350 px, large type,
direct labels instead of a legend):

    python experiments/r01b_plot.py r01b_phone.png --social
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
from models import R01B_GAMMA, R01B_SOLID, R01B_TOL, r01b_albedo_factor  # noqa: E402

from thermal_network import albedo_view_factor  # noqa: E402
from thermal_network.orbit import EARTH_RADIUS  # noqa: E402

COLORS = {0.0: "#257de0", 60.0: "#f47230", 90.0: "#00b894"}  # by theta_s
STYLES = {None: ("-", "o"), 0.0: ("-", "o"), 90.0: ("--", "s"), 180.0: (":", "^")}  # by phi_c
TEXT = "#333333"
GRID = "#e5e5e5"


def simple_factor(theta_s: float, altitude_km: float) -> float:
    g, t = np.radians(R01B_GAMMA), np.radians(theta_s)
    sun = np.array([np.sin(t), 0.0, np.cos(t)])
    normal = np.array([np.sin(g), 0.0, -np.cos(g)])
    H = (EARTH_RADIUS + altitude_km * 1e3) / EARTH_RADIUS
    return float(albedo_view_factor(sun, normal, H, model="simple")[0, 0])


def main(path: str) -> None:
    altitudes = np.linspace(600.0, 3600.0, 61)
    curves = sorted(
        {(theta, phi) for theta, phi, _, _ in R01B_SOLID}, key=lambda c: (c[0], c[1] or 0)
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    for theta in (0.0, 60.0):
        simple = [simple_factor(theta, h) for h in altitudes]
        label = "simple model F_E cos θ_s" if theta == 0.0 else None
        ax.plot(altitudes, simple, color="#9c9c9c", lw=1.2, ls="-.", label=label, zorder=1)

    worst = 0.0
    for theta, phi in curves:
        ls, marker = STYLES[phi]
        color = COLORS[theta]
        exact = [r01b_albedo_factor(theta, phi, h) for h in altitudes]
        name = f"θ_s = {theta:.0f}°" + ("" if phi is None else f", φ_c = {phi:.0f}°")
        ax.plot(altitudes, exact, color=color, ls=ls, lw=2.0, label=name, zorder=2)
        pts = [(h, v) for t, p, h, v in R01B_SOLID if t == theta and p == phi]
        h_pts, v_pts = zip(*pts, strict=True)
        ax.plot(h_pts, v_pts, ls="none", marker=marker, ms=7, mfc="white", mec=color, mew=1.6,
                zorder=3)  # fmt: skip
        worst = max(worst, max(abs(r01b_albedo_factor(theta, phi, h) - v) for h, v in pts))

    ax.plot([], [], ls="none", marker="o", ms=7, mfc="white", mec=TEXT, label="read from Fig. 18")
    for theta in COLORS:  # direct label beside each group, at the mean of its curves
        ends = [r01b_albedo_factor(theta, phi, altitudes[-1]) for t, phi in curves if t == theta]
        ax.text(3650, float(np.mean(ends)), f"θ_s = {theta:.0f}°", color=TEXT, fontsize=9,
                va="center")  # fmt: skip
    ax.set_xlim(600, 3900)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("altitude [km]", color=TEXT)
    ax.set_ylabel("albedo factor of the plate", color=TEXT)
    ax.set_title(
        f"R-01b: plate tilted {R01B_GAMMA:.0f}° from nadir — exact model vs NASA TN D-2750 "
        f"Fig. 18\nworst difference {worst:.3f} (tolerance {R01B_TOL})",
        fontsize=10, color=TEXT, loc="left",
    )  # fmt: skip
    ax.grid(color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"wrote {path}; worst difference {worst:.4f}")


def main_social(path: str) -> None:
    """Same data and model, laid out for a phone screen: 1080 x 1350 px (4:5),
    large type, direct labels instead of a legend."""
    altitudes = np.linspace(600.0, 3600.0, 61)
    curves = sorted({(t, p) for t, p, _, _ in R01B_SOLID}, key=lambda c: (c[0], c[1] or 0))
    worst = max(abs(r01b_albedo_factor(t, p, h) - v) for t, p, h, v in R01B_SOLID)
    fig = plt.figure(figsize=(7.2, 9.0), dpi=150)
    ax = fig.add_axes((0.14, 0.17, 0.62, 0.62))

    for theta in (0.0, 60.0):
        simple = [simple_factor(theta, h) for h in altitudes]
        ax.plot(altitudes, simple, color="#8c8c8c", lw=2.0, ls="-.", zorder=1)
    ax.text(3650, simple_factor(0.0, 3600.0) + 0.02, "textbook\nshortcut", color="#6e6e6e",
            fontsize=13, va="bottom", linespacing=1.0)  # fmt: skip

    for theta, phi in curves:
        ls, marker = STYLES[phi]
        color = COLORS[theta]
        ax.plot(altitudes, [r01b_albedo_factor(theta, phi, h) for h in altitudes],
                color=color, ls=ls, lw=3.0, zorder=2)  # fmt: skip
        pts = [(h, v) for t, p, h, v in R01B_SOLID if t == theta and p == phi]
        h_pts, v_pts = zip(*pts, strict=True)
        ax.plot(h_pts, v_pts, ls="none", marker=marker, ms=10, mfc="white", mec=color, mew=2.2,
                zorder=3)  # fmt: skip

    names = {0.0: "Sun overhead", 60.0: "Sun 60° from\noverhead", 90.0: "Sun on the\nhorizon"}
    for theta, name in names.items():
        ends = [r01b_albedo_factor(t, p, altitudes[-1]) for t, p in curves if t == theta]
        y = float(np.mean(ends)) + (-0.035 if theta == 0.0 else 0.0)
        ax.text(3650, y, name, color=COLORS[theta], fontsize=14, va="center",
                weight="bold", linespacing=1.0)  # fmt: skip

    ax.set_xlim(600, 3600)
    ax.set_ylim(0, 0.75)
    ax.set_xticks([1000, 2000, 3000])
    ax.set_xlabel("altitude [km]", color=TEXT, fontsize=15)
    ax.set_ylabel("albedo factor", color=TEXT, fontsize=15)
    ax.tick_params(colors=TEXT, labelsize=13)
    ax.grid(color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.text(0.06, 0.955, "Model vs a 1965 NASA chart:", fontsize=21, weight="bold", color=TEXT)
    fig.text(0.06, 0.91, f"{len(R01B_SOLID)} points, max difference {worst:.3f}",
             fontsize=21, weight="bold", color=TEXT)  # fmt: skip
    fig.text(0.06, 0.865, f"Albedo factor of a plate tilted {R01B_GAMMA:.0f}° from nadir",
             fontsize=14, color=TEXT)  # fmt: skip
    fig.text(0.06, 0.835, "Lines: thermal-network model.  Markers: read from the chart.",
             fontsize=12, color="#555555")  # fmt: skip
    fig.text(0.06, 0.06, "Line styles: plate tilted towards, sideways to, or away from the Sun.",
             fontsize=11, color="#555555")  # fmt: skip
    fig.text(0.06, 0.035, "Chart: NASA TN D-2750 (1965), Fig. 18 (Convair integration, 1961).",
             fontsize=11, color="#555555")  # fmt: skip
    fig.text(0.06, 0.01, "github.com/parlatirsemih-cmd/thermal-network", fontsize=11,
             color="#555555")  # fmt: skip
    fig.savefig(path, dpi=150)
    print(f"wrote {path}; worst difference {worst:.4f}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--social":
        main_social(sys.argv[1])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "docs/images/r01b_bannister.png")
