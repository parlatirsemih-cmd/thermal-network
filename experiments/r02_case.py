"""R-02 shared specification and output contract only. All inputs are illustrative SI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

LENGTH, WIDTH, THICKNESS = 0.12, 0.08, 0.002
K, RHO, CP = 120.0, 2700.0, 900.0
BATH = 280.0  # initial temperature, edge mount and black surroundings [K]
CONTACT = 0.25  # total W/K along x=0
EMISSIVITY = 0.80  # one broad face only
POWER, OFF, END = 6.0, 60, 180  # W and seconds
# Rectangles (x0, x1, y0, y1) measured from the lower left corner, metres.
HEATER = (0.06, 0.10, 0.02, 0.04)
PATCHES = {
    "mount": (0.00, 0.02, 0.02, 0.04),
    "heater": (0.06, 0.08, 0.02, 0.04),
    "upper": (0.06, 0.08, 0.06, 0.08),
    "far": (0.10, 0.12, 0.00, 0.02),
}
HEADER = "time_s," + ",".join(name + "_K" for name in PATCHES)
TOL_K = 0.15
TOL_BALANCE = 1e-7  # largest cumulative imbalance divided by the full pulse energy
Array = NDArray[np.float64]


@dataclass(frozen=True)
class History:
    """Patch means at 0, 1, ..., END s, plus whole-plate energy diagnostics."""

    temperature: Array
    stored_J: float
    mount_J: float
    radiation_J: float
    balance: float
    supplied_J: float = POWER * OFF

    def __post_init__(self) -> None:
        t = self.temperature
        if t.shape != (END + 1, len(PATCHES)) or not np.isfinite(t).all() or np.any(t <= 0):
            raise ValueError("invalid plate temperature history")
        if not np.allclose(t[0], BATH, atol=1e-9, rtol=0):
            raise ValueError("unexpected initial temperature")
        totals = np.array([self.stored_J, self.mount_J, self.radiation_J, self.balance])
        if not np.isfinite(totals).all() or not 0 <= self.balance <= TOL_BALANCE:
            raise RuntimeError(f"plate energy balance failed ({self.balance:g})")
        if not np.isfinite(self.supplied_J) or self.supplied_J <= 0:
            raise ValueError("invalid input energy")
        if abs(totals[:3].sum() - self.supplied_J) > TOL_BALANCE * self.supplied_J:
            raise RuntimeError("final energy does not match the pulse")


def validate(n: int, rate: int, contact: float, eps: float) -> None:
    """Integer subdivisions per 20 mm and integration steps per second."""
    if any(type(x) is not int or x < 1 for x in (n, rate)):
        raise ValueError("n and rate must be positive integers")
    if not np.isfinite(contact) or contact < 0 or not 0 <= eps <= 1:
        raise ValueError("require finite contact >= 0 W/K and 0 <= eps <= 1")


def heater_profile(power_W: Array | None = None) -> Array:
    """One finite heater setting for each [t,t+1) second, starting at t=0.

    Require positive total energy for the relative balance check.
    """
    if power_W is None:
        return np.where(np.arange(END) < OFF, POWER, 0.0)
    p = np.asarray(power_W)
    if p.shape != (END,) or p.dtype.kind not in "iuf":
        raise ValueError(f"expected {END} real heater settings in W")
    p = p.astype(float)
    if not np.isfinite(p).all() or np.any(p < 0) or not 0 < p.sum() < np.inf:
        raise ValueError("heater power must be finite, nonnegative and supply positive energy")
    return p
