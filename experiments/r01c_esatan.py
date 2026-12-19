"""R-01c: albedo on a flat plate against ESATAN-TMS (Meijering 2024).

Reference: F. S. Meijering, "Modular Thermal Analysis for CubeSats and
PocketQubes", MSc thesis, TU Delft, 2024, section 4.1 and Table 4.1
(https://resolver.tudelft.nl/uuid:74339e69-0fdb-4ce9-96d1-a909e729fb96).
The ESATAN-TMS flux time series behind that table are in the thesis
repository, https://github.com/FrankMeijering/ThermalAnalysis, folder
``ESATAN/`` (checked at commit 2658c76). The repository states no licence, so
the files are not copied here: clone it and pass its path.

Six cases, one plate with alpha = eps = 1: facing the flight direction at
408 km for beta = 0, 45 and 80 deg, at 300 and 1000 km for beta = 0, and
facing nadir at 408 km, beta = 0. Each file gives the absorbed albedo, Earth
IR and direct solar flux over one orbit, starting at orbit noon (D-022).

What is compared: the albedo series against a * S * F_a with F_a from the
exact cap integral and from the simple model F_E cos(theta_ss) (D-016).
ESATAN's albedo coefficient a is not stated, so one a is fitted by least
squares to all six cases together (and, for information, one per case);
S = 1414 W/m^2 is inferred from the direct-solar peaks, which the script
checks. Error: RMSE over the ESATAN samples of a case, in % of that case's
mean ESATAN albedo. The thesis defines its % differently (its code divides
by the mean of its own model on a fine angle grid and drops outliers), so
its Table 4.1 is shown for the pattern, not compared number by number. The
samples are not equally spaced in time; the RMSE weights them equally. A
leave-one-out column fits a to the other five cases and tests the sixth.

Run:  python experiments/r01c_esatan.py PATH_TO_ThermalAnalysis [--plot FILE.png]
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from thermal_network import CircularOrbit, albedo_view_factor, earth_view_factor
from thermal_network.environment import local_frame
from thermal_network.orbit import EARTH_RADIUS

COMMIT = "2658c76"
SOLAR = 1414.0  # W/m^2, inferred from the direct-solar peaks (checked below)
TOLERANCE = 3.0  # % of the mean albedo, per case, exact model with one a for all
FIXED_A = 0.30  # for information: a common textbook value
RAM = (1.0, 0.0, 0.0)  # local frame: x ram, y orbit normal, z zenith
NADIR = (0.0, 0.0, -1.0)
HEADER = ["Albedo Absorbed Heat Flux", "Planet Absorbed Heat Flux", "Solar Direct Heat Flux"]


@dataclass(frozen=True)
class Case:
    file: str
    label: str
    altitude: float  # m
    beta_deg: float
    normal: tuple[float, float, float]
    thesis_albedo_pct: float  # Table 4.1, albedo RMSE of the thesis code, % (for comparison)


CASES = [
    Case("BetaZero_Z_408km.csv", "flight dir., 408 km, β = 0°", 408e3, 0.0, RAM, 14.1),
    Case("BetaZero_Xm_408km.csv", "nadir, 408 km, β = 0°", 408e3, 0.0, NADIR, 5.8),
    Case("Beta45_Z_408km.csv", "flight dir., 408 km, β = 45°", 408e3, 45.0, RAM, 14.2),
    Case("Beta80_Z_408km.csv", "flight dir., 408 km, β = 80°", 408e3, 80.0, RAM, 21.7),
    Case("BetaZero_Z_300km.csv", "flight dir., 300 km, β = 0°", 300e3, 0.0, RAM, 11.7),
    Case("BetaZero_Z_1000km.csv", "flight dir., 1000 km, β = 0°", 1000e3, 0.0, RAM, 23.4),
]


@dataclass(frozen=True)
class Series:
    """One ESATAN case and our albedo factors at its sample times."""

    case: Case
    phase: NDArray[np.float64]  # orbit angle from noon [rad]
    albedo: NDArray[np.float64]  # ESATAN absorbed albedo flux [W/m^2]
    ir: NDArray[np.float64]
    solar: NDArray[np.float64]
    f_exact: NDArray[np.float64]  # S * F_a, i.e. the albedo flux for a = 1
    f_simple: NDArray[np.float64]
    solar_ours: NDArray[np.float64]


def read_esatan(path: Path) -> tuple[NDArray[np.float64], ...]:
    """Time, albedo, Earth IR and direct solar columns of one ESATAN export."""
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    names = rows[5][1::2]
    if names != HEADER:
        raise SystemExit(f"{path.name}: unexpected columns {names}")
    data = np.array([[float(x) for x in r] for r in rows[6:] if r and r[0]])
    t = data[:, 0]
    if not (np.allclose(data[:, 2], t) and np.allclose(data[:, 4], t)):
        raise SystemExit(f"{path.name}: the three time columns differ")
    return t, data[:, 1], data[:, 3], data[:, 5]


def evaluate(case: Case, folder: Path) -> Series:
    t, albedo, ir, solar = read_esatan(folder / case.file)
    # Each file covers exactly one orbit from noon; match by orbit angle, since
    # ESATAN's period differs from ours by 0.03–0.05 % across the tested altitudes.
    phase = 2.0 * math.pi * t / t[-1]
    orbit = CircularOrbit(altitude=case.altitude, beta_deg=case.beta_deg)
    tt = phase / (2.0 * math.pi) * orbit.period
    sun = np.einsum("kij,i->kj", local_frame(orbit, tt), orbit.sun_direction())
    normal = np.array(case.normal)
    H = orbit.radius / EARTH_RADIUS
    f_exact = SOLAR * albedo_view_factor(sun, normal, H)[:, 0]
    f_simple = SOLAR * albedo_view_factor(sun, normal, H, model="simple")[:, 0]
    lit = ~orbit.in_shadow(tt)
    solar_ours = SOLAR * np.clip(sun @ normal, 0.0, None) * lit
    return Series(case, phase, albedo, ir, solar, f_exact, f_simple, solar_ours)


def fit_a(series: list[Series], model: str) -> float:
    """Least-squares albedo coefficient over the given cases."""
    f = np.concatenate([getattr(s, f"f_{model}") for s in series])
    y = np.concatenate([s.albedo for s in series])
    return float(f @ y / (f @ f))


def rmse_pct(s: Series, model: str, a: float) -> float:
    f = getattr(s, f"f_{model}")
    return 100.0 * math.sqrt(float(np.mean((a * f - s.albedo) ** 2))) / float(s.albedo.mean())


def check_commit(folder: Path) -> None:
    try:
        head = subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        print(f"note: could not read the commit of {folder}; checked against {COMMIT}")
        return
    if not head.startswith(COMMIT):
        print(f"WARNING: {folder} is at {head[:7]}, the numbers were checked at {COMMIT}")


def report(series: list[Series]) -> tuple[float, float]:
    print("Inputs inferred from the ESATAN data")
    print("| Case | Peak direct solar, ESATAN / ours | Implied Earth IR [W/m²] |")
    print("|---|---|---|")
    for s in series:
        orbit = CircularOrbit(altitude=s.case.altitude, beta_deg=s.case.beta_deg)
        gamma = math.acos(-s.case.normal[2])  # angle between normal and nadir
        f_e = float(earth_view_factor(gamma, orbit.radius / EARTH_RADIUS)[0])
        ratio = s.solar.max() / s.solar_ours.max()
        print(f"| {s.case.label} | {ratio:.5f} | {float(s.ir.mean()) / f_e:.1f} |")

    a_exact, a_simple = fit_a(series, "exact"), fit_a(series, "simple")
    print()
    print(f"Albedo, one a for all six cases: exact a = {a_exact:.4f}, simple a = {a_simple:.4f}")
    print(
        "| Case | Samples | Exact | Simple | Exact, a from the other five | Exact, own a "
        f"| Simple, own a | Exact, a = {FIXED_A} | Simple, a = {FIXED_A} "
        "| Thesis code (Table 4.1, own definition) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    worst = 0.0
    for k, s in enumerate(series):
        e = rmse_pct(s, "exact", a_exact)
        worst = max(worst, e)
        own_e, own_s = fit_a([s], "exact"), fit_a([s], "simple")
        held_out = fit_a(series[:k] + series[k + 1 :], "exact")
        print(
            f"| {s.case.label} | {len(s.albedo)} | {e:.1f} % "
            f"| {rmse_pct(s, 'simple', a_simple):.1f} % "
            f"| {rmse_pct(s, 'exact', held_out):.1f} % "
            f"| {rmse_pct(s, 'exact', own_e):.2f} % (a = {own_e:.3f}) "
            f"| {rmse_pct(s, 'simple', own_s):.1f} % (a = {own_s:.3f}) "
            f"| {rmse_pct(s, 'exact', FIXED_A):.1f} % | {rmse_pct(s, 'simple', FIXED_A):.1f} % "
            f"| {s.case.thesis_albedo_pct:.1f} % |"
        )
    status = "pass" if worst <= TOLERANCE else "FAIL"
    print(f"\nR-01c: worst exact-model error {worst:.1f} % (tolerance {TOLERANCE} %): {status}")
    return a_exact, a_simple


def plot(series: list[Series], a_exact: float, a_simple: float, path: str) -> None:
    import matplotlib.pyplot as plt

    text, grid = "#333333", "#e5e5e5"
    shown = [s for s in series if s.case.file in ("BetaZero_Z_408km.csv", "BetaZero_Z_1000km.csv")]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), sharey=True)
    for ax, s in zip(axes, shown, strict=True):
        order = np.argsort(s.phase)
        deg = np.degrees(s.phase[order])
        dense = evaluate_dense(s.case)
        ax.plot(dense[0], a_simple * dense[2], color="#9c9c9c", lw=1.4, ls="-.",
                label=f"simple model F_E cos θ_ss (a = {a_simple:.3f})")  # fmt: skip
        ax.plot(dense[0], a_exact * dense[1], color="#257de0", lw=2.0,
                label=f"exact model (a = {a_exact:.3f})")  # fmt: skip
        ax.plot(deg, s.albedo[order], ls="none", marker="o", ms=5, mfc="white", mec=text,
                mew=1.2, label="ESATAN-TMS (Meijering 2024)")  # fmt: skip
        e, sm = rmse_pct(s, "exact", a_exact), rmse_pct(s, "simple", a_simple)
        ax.set_title(f"{s.case.label}\nRMSE: exact {e:.1f} %, simple {sm:.1f} % of mean",
                     fontsize=10, color=text, loc="left")  # fmt: skip
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel("orbit angle from noon [deg]", color=text)
        ax.grid(color=grid, lw=0.8)
        ax.tick_params(colors=text)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("absorbed albedo flux [W/m²]", color=text)
    axes[0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.8))
    fig.suptitle("R-01c: albedo on a plate facing the flight direction, against ESATAN-TMS",
                 fontsize=11, color=text, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def evaluate_dense(case: Case) -> tuple[NDArray[np.float64], ...]:
    """Our two albedo series (a = 1) on a fine grid, for the plot lines."""
    orbit = CircularOrbit(altitude=case.altitude, beta_deg=case.beta_deg)
    phase = np.linspace(0.0, 2.0 * math.pi, 721)
    tt = phase / (2.0 * math.pi) * orbit.period
    sun = np.einsum("kij,i->kj", local_frame(orbit, tt), orbit.sun_direction())
    H = orbit.radius / EARTH_RADIUS
    normal = np.array(case.normal)
    exact = SOLAR * albedo_view_factor(sun, normal, H)[:, 0]
    simple = SOLAR * albedo_view_factor(sun, normal, H, model="simple")[:, 0]
    return np.degrees(phase), exact, simple


def main() -> None:
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    folder = Path(args[0])
    if not (folder / "ESATAN").is_dir():
        raise SystemExit(f"{folder} has no ESATAN/ folder; pass the path of the cloned repository")
    check_commit(folder)
    series = [evaluate(c, folder / "ESATAN") for c in CASES]
    a_exact, a_simple = report(series)
    if "--plot" in args:
        plot(series, a_exact, a_simple, args[args.index("--plot") + 1])


if __name__ == "__main__":
    main()
