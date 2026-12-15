"""Numerical reference for view factors between flat polygons (V-15).

Two steps, neither shared with ``thermal_network.view_factors``:

1. From a surface element at p with unit normal n to a flat polygon with
   vertices v_k, Lambert's contour formula (Howell, "Thermal Radiation Heat
   Transfer", contour integration):

       F_dA = (1 / 2 pi) * | sum_k gamma_k (n . g_k) |,

   with gamma_k the angle that edge k subtends at p and g_k the unit normal
   of the plane through p and that edge.
2. Gauss-Legendre over the emitting rectangle. The integrand is smooth for
   separated rectangles; for rectangles sharing an edge it is singular along
   that edge, and the error falls roughly as 1/N^4 (checked: 3.8e-6 at
   N = 16, 1.6e-8 at N = 64, 1.0e-9 at N = 128).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def element_to_polygon(
    points: NDArray[np.float64], normal: NDArray[np.float64], vertices: NDArray[np.float64]
) -> NDArray[np.float64]:
    """F from surface elements at ``points`` (m, 3) with one ``normal`` to the
    polygon ``vertices`` (k, 3), wound either way."""
    v = vertices[None, :, :] - points[:, None, :]
    w = np.roll(v, -1, axis=1)
    c = np.cross(v, w)
    norm = np.linalg.norm(c, axis=2)
    gamma = np.arctan2(norm, np.einsum("mkj,mkj->mk", v, w))
    g = c / norm[..., None]
    total = np.einsum("mk,mkj,j->m", gamma, g, normal)
    return np.asarray(np.abs(total) / (2.0 * np.pi), dtype=np.float64)


def rectangle_to_polygon(
    origin: NDArray[np.float64],
    side_u: NDArray[np.float64],
    side_v: NDArray[np.float64],
    vertices: NDArray[np.float64],
    n: int,
) -> float:
    """F from the rectangle origin + s side_u + t side_v (s, t in [0, 1]),
    normal along side_u x side_v, to the polygon, with n x n Gauss points."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    s, t = np.meshgrid(x, x, indexing="ij")
    points = origin + s.reshape(-1, 1) * side_u + t.reshape(-1, 1) * side_v
    normal = np.cross(side_u, side_v)
    normal = normal / np.linalg.norm(normal)
    weights = np.outer(w, w).reshape(-1)
    return float(weights @ element_to_polygon(points, normal, vertices))


def parallel_reference(a: float, b: float, c: float, n: int = 32) -> float:
    """Aligned a x b rectangles at distance c, numerically."""
    top = np.array([[0.0, 0.0, c], [a, 0.0, c], [a, b, c], [0.0, b, c]])
    return rectangle_to_polygon(
        np.zeros(3), np.array([a, 0.0, 0.0]), np.array([0.0, b, 0.0]), top, n
    )


def perpendicular_reference(common: float, own: float, other: float, n: int = 64) -> float:
    """common x own rectangle (z = 0) to common x other rectangle (y = 0),
    sharing the edge along x, numerically."""
    wall = np.array([[0.0, 0.0, 0.0], [common, 0.0, 0.0], [common, 0.0, other], [0.0, 0.0, other]])
    return rectangle_to_polygon(
        np.zeros(3), np.array([common, 0.0, 0.0]), np.array([0.0, own, 0.0]), wall, n
    )
