"""Penumbra transit times and the sunlit-time error of the cylindrical shadow (D-014).

For a circular orbit of altitude h and beta angle beta, the angle theta between
the Earth's centre and the Sun's centre, seen from the satellite, follows

    cos(theta) = -cos(beta) cos(u),

with u the orbit angle from orbit noon. The Earth's disk has angular radius
rho_E = asin(R_E / r), the Sun's rho_S = asin(R_sun / AU). The penumbra is
rho_E - rho_S < theta < rho_E + rho_S; the edge of the cylindrical shadow is
theta = rho_E (Sun centre on the limb).

The visible fraction of the solar disk is computed from the exact overlap of
two spherical caps (uniform disk, no limb darkening, no atmosphere) and
checked against brute-force sampling of the disk. The sunlit-time difference
per orbit is the integral of (visible fraction - cylinder sunlit flag) over
both transits; positive means the penumbra model has more sunlight.

Constants: R_E (WGS 84) and mu from thermal_network.orbit; nominal solar
radius 695 700 km (IAU 2015 Resolution B3); AU = 149 597 870 700 m (IAU 2012
Resolution B2).

It also prints, per altitude, the beta band of partial eclipses (penumbra
only), around the cylinder's critical beta.

Run:  python experiments/penumbra.py
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from thermal_network import CircularOrbit
from thermal_network.orbit import EARTH_RADIUS

SOLAR_RADIUS = 695_700e3  # m, IAU 2015 nominal
AU = 149_597_870_700.0  # m, IAU 2012
RHO_SUN = math.asin(SOLAR_RADIUS / AU)  # ~0.2665 deg

CASES = {400e3: (0.0, 30.0, 50.0, 60.0, 65.0, 68.0, 70.0), 800e3: (0.0, 30.0, 50.0, 60.0, 62.0)}


def cap_overlap(a1: float, a2: float, theta: float) -> float:
    """Solid angle of the intersection of two spherical caps of angular radii
    a1, a2 whose centres are theta apart."""
    if theta >= a1 + a2:
        return 0.0
    if theta <= abs(a1 - a2):
        return 2.0 * math.pi * (1.0 - math.cos(min(a1, a2)))
    c, s = math.cos, math.sin
    A = math.acos((c(theta) - c(a1) * c(a2)) / (s(a1) * s(a2)))
    B = math.acos((c(a2) - c(theta) * c(a1)) / (s(theta) * s(a1)))
    C = math.acos((c(a1) - c(theta) * c(a2)) / (s(theta) * s(a2)))
    return 2.0 * (math.pi - A - c(a1) * B - c(a2) * C)


def visible_fraction(theta: float, rho_earth: float) -> float:
    """Fraction of the solar disk not hidden by the Earth."""
    sun = 2.0 * math.pi * (1.0 - math.cos(RHO_SUN))
    return 1.0 - cap_overlap(RHO_SUN, rho_earth, theta) / sun


def visible_fraction_sampled(theta: float, rho_earth: float, n: int = 1500) -> float:
    """Brute-force check: sample the solar disk on an n x n grid."""
    x = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    X, Y = np.meshgrid(x, x)
    inside = X**2 + Y**2 <= 1.0
    t = math.tan(RHO_SUN)
    p = np.stack([X[inside] * t, Y[inside] * t, np.ones(int(inside.sum()))], axis=1)
    p /= np.linalg.norm(p, axis=1)[:, None]
    earth = np.array([math.sin(theta), 0.0, math.cos(theta)])
    return float(np.mean(p @ earth < math.cos(rho_earth)))


def transit(altitude: float, beta_deg: float) -> tuple[float, bool, float] | None:
    """(penumbra transit time [s], umbra reached, sunlit-time difference per
    orbit [s]), or None if the orbit never enters the penumbra."""
    orbit = CircularOrbit(altitude=altitude, beta_deg=beta_deg)
    rho_e = math.asin(EARTH_RADIUS / orbit.radius)
    cb = math.cos(math.radians(beta_deg))

    def u_at(theta: float) -> float | None:  # orbit angle in [0, pi] where theta is reached
        x = -math.cos(theta) / cb
        return math.acos(x) if -1.0 <= x <= 1.0 else None

    u_out = u_at(rho_e + RHO_SUN)
    if u_out is None:
        return None
    u_in = u_at(rho_e - RHO_SUN)
    u_end = u_in if u_in is not None else math.pi
    u_edge = u_at(rho_e)

    def theta(u: float) -> float:
        return math.acos(max(-1.0, min(1.0, -cb * math.cos(u))))

    def excess(u: float) -> float:
        th = theta(u)
        return visible_fraction(th, rho_e) - (1.0 if th > rho_e else 0.0)

    points = [u_edge] if u_edge is not None else None
    value, _ = quad(excess, u_out, u_end, points=points, limit=200, epsabs=1e-11)
    seconds_per_radian = orbit.period / (2.0 * math.pi)
    duration = (u_end - u_out) * seconds_per_radian
    return duration, u_in is not None, 2.0 * value * seconds_per_radian


def partial_band(altitude: float, step: float = 0.01) -> tuple[float, float]:
    """Beta range [deg] (to ``step``) where the orbit sees only a partial
    eclipse: from the last beta with an umbra to the first with no penumbra."""
    b_star = CircularOrbit(altitude=altitude, beta_deg=0.0).beta_critical_deg
    b = math.floor((b_star - 2.0) / step) * step
    last_umbra = b
    with warnings.catch_warnings():  # only the umbra flag is used, not the sunlit-time integral
        warnings.simplefilter("ignore", IntegrationWarning)
        while (result := transit(altitude, b)) is not None:
            if result[1]:
                last_umbra = b
            b += step
    return last_umbra, b


def main() -> None:
    rho_e = math.asin(EARTH_RADIUS / (EARTH_RADIUS + 400e3))
    thetas = [rho_e + d * RHO_SUN for d in (-0.9, -0.5, 0.0, 0.5, 0.9)]
    worst = max(
        abs(visible_fraction(th, rho_e) - visible_fraction_sampled(th, rho_e)) for th in thetas
    )
    print(f"Check: cap-overlap formula vs disk sampling, worst difference {worst:.1e}\n")

    print("| Orbit | beta | Penumbra transit | Sunlit-time difference per orbit | % of period |")
    print("|---|---|---|---|---|")
    for altitude, betas in CASES.items():
        period = CircularOrbit(altitude=altitude, beta_deg=0.0).period
        for beta in betas:
            result = transit(altitude, beta)
            label = f"{altitude / 1e3:.0f} km | {beta:.0f}°"
            if result is None:
                print(f"| {label} | no eclipse | – | – |")
                continue
            duration, umbra, diff = result
            note = "" if umbra else " (partial only)"
            share = 100.0 * diff / period
            print(f"| {label} | {duration:.1f} s{note} | {diff:+.3f} s | {share:.4f} |")
    print()
    for altitude in CASES:
        lo, hi = partial_band(altitude)
        b_star = CircularOrbit(altitude=altitude, beta_deg=0.0).beta_critical_deg
        print(
            f"{altitude / 1e3:.0f} km: umbra up to beta = {lo:.2f}°, partial eclipse only up to "
            f"{hi:.2f}°, cylinder edge beta* = {b_star:.2f}°"
        )


if __name__ == "__main__":
    main()
