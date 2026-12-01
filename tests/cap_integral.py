"""Numerical reference: integral over the Earth cap seen by a small flat surface.

For a surface element at distance H (in Earth radii) from the centre, with unit
normal n, and a weight w(P) on the Earth's surface (P a unit vector):

    I = (1/pi) * integral over the visible cap of w(P) cos(theta_s) cos(theta_e) / d^2 dA

with theta_s the angle at the surface, theta_e the angle at the Earth and d the
distance, all in units of the Earth radius. With w = 1, I is the view factor
F_E (V-10); with w = max(0, P . s_hat) it is the albedo factor of a
Lambertian, uniformly reflecting Earth (D-016).

Brute force by design: Gauss-Legendre in the polar angle psi from the
sub-satellite point (0 .. arccos(1/H)) and the midpoint rule in the azimuth.
It shares no formula with ``earth_view_factor``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Weight = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def cap_integral(
    normal: NDArray[np.float64],
    H: float,
    weight: Weight | None = None,
    n_psi: int = 1200,
    n_phi: int = 2400,
) -> float:
    """Cap integral for a surface at (0, 0, H); ``normal`` in the same frame."""
    return float(cap_integrals(np.atleast_2d(normal), H, weight, n_psi, n_phi)[0])


def cap_integrals(
    normals: NDArray[np.float64],
    H: float,
    weight: Weight | None = None,
    n_psi: int = 1200,
    n_phi: int = 2400,
) -> NDArray[np.float64]:
    """``cap_integral`` for several normals (shape (k, 3)) in one pass."""
    psi_max = np.arccos(1.0 / H)
    xg, wg = np.polynomial.legendre.leggauss(n_psi)
    psi = 0.5 * psi_max * (xg + 1.0)
    w_psi = 0.5 * psi_max * wg
    phi = (np.arange(n_phi) + 0.5) * 2.0 * np.pi / n_phi
    w_phi = 2.0 * np.pi / n_phi

    PS, PH = np.meshgrid(psi, phi, indexing="ij")
    P = np.stack([np.sin(PS) * np.cos(PH), np.sin(PS) * np.sin(PH), np.cos(PS)], axis=-1)
    d = P - np.array([0.0, 0.0, H])
    dist = np.linalg.norm(d, axis=-1)
    cos_e = np.clip(-np.sum(P * d, axis=-1) / dist, 0.0, None)
    common = cos_e / dist**2 * np.sin(PS) * w_psi[:, None] * w_phi / np.pi
    if weight is not None:
        common = common * weight(P)
    out = []
    for n in np.asarray(normals, dtype=np.float64):
        cos_s = np.clip((d @ n) / dist, 0.0, None)
        out.append(float((cos_s * common).sum()))
    return np.array(out)


def tilted_normal(gamma: float) -> NDArray[np.float64]:
    """Normal at angle ``gamma`` from nadir (-z), tilted towards +x."""
    return np.array([np.sin(gamma), 0.0, -np.cos(gamma)])
