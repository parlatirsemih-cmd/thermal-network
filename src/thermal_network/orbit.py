"""Circular orbit geometry: period, beta angle and eclipse (D-014).

Frame: the orbit lies in the x-y plane, z is the orbit normal, and x points to
"orbit noon", the point of the orbit closest to the Sun. The Sun direction is
then s = (cos beta, 0, sin beta), where beta is the angle between the Sun
direction and the orbit plane. The satellite is at angle u from orbit noon:
r_hat = (cos u, sin u, 0), with u = phase + 2 pi t / P.

The Earth's shadow is a cylinder of radius R_E along -s (D-014). Its edge is
where the line from the satellite to the Sun's centre grazes the Earth, i.e.
the middle of the penumbra.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

EARTH_RADIUS: float = 6_378_137.0
"""Equatorial radius of the Earth [m] (WGS 84)."""

EARTH_MU: float = 3.986004418e14
"""Gravitational parameter of the Earth [m^3 s^-2] (WGS 84 / IERS)."""


@dataclass(frozen=True)
class CircularOrbit:
    """A circular orbit with a fixed beta angle.

    Attributes:
        altitude: Height above the equatorial radius [m], at least 100_000.
            Use 400e3 for 400 km. The floor guards against km/m mix-ups.
        beta_deg: Beta angle [deg], between -90 and 90.
        phase_deg: Angle from orbit noon at t = 0 [deg].
    """

    altitude: float
    beta_deg: float
    phase_deg: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.altitude) and self.altitude >= 100_000.0):
            raise ValueError(
                f"altitude is in metres and must be finite and >= 100_000 m, "
                f"got {self.altitude!r}. Use 400e3 for 400 km."
            )
        if not (math.isfinite(self.beta_deg) and -90.0 <= self.beta_deg <= 90.0):
            raise ValueError(f"beta_deg must be within [-90, 90], got {self.beta_deg!r}")
        if not math.isfinite(self.phase_deg):
            raise ValueError(f"phase_deg must be finite, got {self.phase_deg!r}")

    @property
    def radius(self) -> float:
        """Orbit radius [m]."""
        return EARTH_RADIUS + self.altitude

    @property
    def period(self) -> float:
        """Orbital period [s] (Kepler: 2 pi sqrt(r^3 / mu))."""
        return 2.0 * math.pi * math.sqrt(self.radius**3 / EARTH_MU)

    @property
    def beta_critical_deg(self) -> float:
        """Beta angle [deg] above which there is no eclipse: arcsin(R_E / r)."""
        return math.degrees(math.asin(EARTH_RADIUS / self.radius))

    @property
    def eclipse_half_angle(self) -> float:
        """Half the orbit arc spent in shadow [rad]; 0 if there is no eclipse.

        In shadow when cos u < -c with c = sqrt(1 - (R_E/r)^2) / cos(beta), so
        the shadow spans u in (pi - arccos c, pi + arccos c).
        """
        c = math.sqrt(1.0 - (EARTH_RADIUS / self.radius) ** 2) / math.cos(
            math.radians(self.beta_deg)
        )
        return math.acos(c) if c < 1.0 else 0.0

    @property
    def eclipse_fraction(self) -> float:
        """Fraction of the orbit in shadow (Gilmore's closed form)."""
        return self.eclipse_half_angle / math.pi

    def angle(self, t: ArrayLike) -> NDArray[np.float64]:
        """Angle from orbit noon u(t) [rad], not wrapped."""
        t = np.asarray(t, dtype=np.float64)
        return np.asarray(
            math.radians(self.phase_deg) + 2.0 * math.pi * t / self.period, dtype=np.float64
        )

    def sun_direction(self) -> NDArray[np.float64]:
        """Unit vector to the Sun in the orbit frame."""
        b = math.radians(self.beta_deg)
        return np.array([math.cos(b), 0.0, math.sin(b)])

    def position(self, t: ArrayLike) -> NDArray[np.float64]:
        """Unit position vectors r_hat(t), shape (len(t), 3)."""
        u = np.atleast_1d(self.angle(t))
        return np.stack([np.cos(u), np.sin(u), np.zeros_like(u)], axis=1)

    def in_shadow(self, t: ArrayLike) -> NDArray[np.bool_]:
        """True where the satellite is inside the cylindrical shadow.

        Computed directly from the vectors (behind the Earth and closer than
        R_E to the Sun line through the Earth's centre), independently of the
        closed form used by ``eclipse_fraction`` and ``eclipse_intervals``.
        """
        r = self.position(t)
        s = self.sun_direction()
        along = r @ s
        across = np.linalg.norm(np.cross(r, s), axis=1) * self.radius
        return np.asarray((along < 0.0) & (across < EARTH_RADIUS), dtype=np.bool_)

    def eclipse_intervals(self, t_end: float) -> list[tuple[float, float]]:
        """Shadow intervals (entry, exit) [s] within [0, t_end], in time order.

        An eclipse in progress at t = 0 or at t_end is clipped to the range.
        """
        if not (math.isfinite(t_end) and t_end > 0.0):
            raise ValueError(f"t_end must be finite and > 0, got {t_end!r}")
        a = self.eclipse_half_angle
        if a == 0.0:
            return []
        P = self.period
        rate = 2.0 * math.pi / P
        u0 = math.radians(self.phase_deg)
        # Entry at u = pi - a + 2 pi k, exit at u = pi + a + 2 pi k.
        k_first = math.floor((u0 - math.pi - a) / (2.0 * math.pi))
        k_last = math.ceil((u0 + rate * t_end - math.pi + a) / (2.0 * math.pi))
        intervals = []
        for k in range(k_first, k_last + 1):
            entry = (math.pi - a + 2.0 * math.pi * k - u0) / rate
            exit_ = (math.pi + a + 2.0 * math.pi * k - u0) / rate
            lo, hi = max(entry, 0.0), min(exit_, t_end)
            if lo < hi:
                intervals.append((lo, hi))
        return intervals
