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

from thermal_network._checks import check_degrees

EARTH_RADIUS: float = 6_378_137.0
"""Equatorial radius of the Earth [m] (WGS 84)."""

EARTH_MU: float = 3.986004418e14
"""Gravitational parameter of the Earth [m^3 s^-2] (WGS 84 / IERS)."""


EARTH_J2 = 1.08262668e-3
SUN_RATE = 2.0 * math.pi / (365.2422 * 86400.0)  # mean solar motion [rad/s]
OBLIQUITY = math.radians(23.44)


def _check_altitude(altitude: float) -> None:
    if not (math.isfinite(altitude) and altitude >= 100_000.0):
        raise ValueError(
            f"altitude is in metres and must be finite and >= 100_000 m, "
            f"got {altitude!r}. Use 400e3 for 400 km."
        )


def sso_inclination(altitude: float) -> float:
    """Inclination [deg] for circular sun synchronism at altitude [m] (D-030).

    Equate the first-order secular J2 node rate to the mean solar rate.
    Raise ValueError where this requires an impossible inclination.
    """
    _check_altitude(altitude)
    radius = EARTH_RADIUS + altitude
    n = math.sqrt(EARTH_MU / radius) / radius
    max_rate = 1.5 * n * EARTH_J2 * (EARTH_RADIUS / radius) ** 2
    if max_rate <= SUN_RATE:
        raise ValueError("no inclined sun-synchronous orbit at this altitude in the J2 model")
    return math.degrees(math.acos(-SUN_RATE / max_rate))


def sso_beta_deg(inclination_deg: float, ltan_h: float, solar_longitude_deg: float) -> float:
    """Signed beta [deg] for a plane tracking the mean Sun (D-030).

    Supply the mean local solar time of the *ascending* node in decimal
    hours [0, 24) and the Sun's ecliptic longitude in degrees from the
    March equinox. The latter is a season angle, periodic in 360 degrees.
    The Earth follows a circular orbit with fixed obliquity. This function
    accepts a prescribed inclination, e.g. for a sweep at a rounded value.
    """
    if not 0.0 < inclination_deg < 180.0:
        raise ValueError("inclination_deg must be between 0 and 180, exclusive")
    check_degrees("inclination_deg", inclination_deg, 2)
    if not 0.0 <= ltan_h < 24.0:
        raise ValueError("ltan_h must be decimal hours in [0, 24), e.g. 10.5 for 10:30")
    if not math.isfinite(solar_longitude_deg):
        raise ValueError("solar_longitude_deg must be finite")
    i = math.radians(inclination_deg)
    lam = math.radians(solar_longitude_deg % 360.0)
    raan = lam + math.radians(15.0 * (ltan_h - 12.0))
    # Sun in equatorial axes, then rotate about z to the ascending node.
    sx, sy = math.cos(lam), math.sin(lam) * math.cos(OBLIQUITY)
    z = math.sin(lam) * math.sin(OBLIQUITY)
    x = sx * math.cos(raan) + sy * math.sin(raan)
    y = sy * math.cos(raan) - sx * math.sin(raan)
    # Rotate about the node line. atan2 remains accurate near +/-90 deg.
    along = y * math.cos(i) + z * math.sin(i)
    normal = z * math.cos(i) - y * math.sin(i)
    return math.degrees(math.atan2(normal, math.hypot(x, along)))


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
        _check_altitude(self.altitude)
        if not (math.isfinite(self.beta_deg) and -90.0 <= self.beta_deg <= 90.0):
            raise ValueError(f"beta_deg must be within [-90, 90], got {self.beta_deg!r}")
        if not math.isfinite(self.phase_deg):
            raise ValueError(f"phase_deg must be finite, got {self.phase_deg!r}")

    @classmethod
    def from_ltan(
        cls, altitude: float, *, ltan_h: float, solar_longitude_deg: float, phase_deg: float = 0.0
    ) -> CircularOrbit:
        """One fixed-beta snapshot of a circular sun-synchronous orbit.

        Altitude is in metres. LTAN is the ascending node's mean local solar
        time in decimal hours. Solar longitude selects the season (0 deg at
        the March equinox, 90 at the June solstice). Phase is measured from
        orbit noon as in the direct constructor. No calendar or propagation
        of the Sun or node is implied. See D-030 and note 04.
        """
        beta = sso_beta_deg(sso_inclination(altitude), ltan_h, solar_longitude_deg)
        return cls(altitude=altitude, beta_deg=beta, phase_deg=phase_deg)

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
