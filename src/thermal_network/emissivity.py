"""Hemispherical emissivity from a measured normal one (D-052).

Data tables of coatings mostly list the emissivity normal to the surface, because
a portable reflectometer measures it in seconds. A node radiates into the whole
hemisphere, so every radiative term of the network needs the hemispherical value:

    eps_h = 2 * integral over mu from 0 to 1 of eps(mu) mu,   mu = cos(angle to normal)

The angular shape eps(mu) comes from Fresnel's equations for a smooth, opaque and
grey surface in vacuum. Its refractive index follows from eps_n: real for
non-metals, m = n + i n for metals (the infrared limit of a good conductor).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

BORDER = 0.4  # eps_n between metals and non-metals, as in the curves of the source
_X, _W = np.polynomial.legendre.leggauss(128)
_MU: NDArray[np.float64] = (_X + 1.0) / 2.0


def hemispherical_emissivity(normal: float, *, metal: bool = False) -> float:
    """Hemispherical emissivity of a surface with the given normal emissivity.

    Non-metals (paint, anodize, glass, plastic) emit less at grazing angles: 0.82
    gives 0.781. Bare metals emit more there: 0.03 gives 0.038.

    Both curves are those of L. Kauder, NASA/TP-2005-212792, figures 1.1-5 and
    1.1-6, and cover the same ranges: normal >= 0.4 without and <= 0.4 with
    ``metal``. Real coatings are rough or partly transparent, so the result is an
    estimate; a measured hemispherical value is better where there is one.
    """
    if not (math.isfinite(normal) and 0.0 < normal <= 1.0):
        raise ValueError(f"normal must be in (0, 1], got {normal!r}")
    if metal and normal > BORDER:
        raise ValueError(f"a bare metal has at most {BORDER}, got {normal!r}: drop metal=True")
    if not metal and normal < BORDER:
        raise ValueError(f"below {BORDER} only bare metals are covered, got {normal!r}: metal=True")
    m: complex
    if metal:  # eps_n = 4 n / (2 n^2 + 2 n + 1), larger root
        b = 4.0 - 2.0 * normal
        n = (b + math.sqrt(b * b - 8.0 * normal * normal)) / (4.0 * normal)
        m = complex(n, n)
    else:  # eps_n = 4 n / (n + 1)^2
        r = math.sqrt(1.0 - normal)
        m = complex((1.0 + r) / (1.0 - r))
    return float(np.sum(_W * _MU * directional_emissivity(m, _MU)))


def directional_emissivity(m: complex, mu: NDArray[np.float64]) -> NDArray[np.float64]:
    """1 - reflectivity for unpolarized radiation at mu = cos(angle to the normal)."""
    c = np.sqrt(m * m - 1.0 + mu * mu)
    s = np.abs((mu - c) / (mu + c)) ** 2
    p = np.abs((m * m * mu - c) / (m * m * mu + c)) ** 2
    result: NDArray[np.float64] = 1.0 - (s + p) / 2.0
    return result
