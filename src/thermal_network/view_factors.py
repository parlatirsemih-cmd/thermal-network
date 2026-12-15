"""View factors between flat rectangles, in closed form (D-023).

F_ij is the fraction of the diffuse radiation leaving surface i that reaches
surface j directly:

    F_ij = 1 / A_i * int_Ai int_Aj cos(th_i) cos(th_j) / (pi r^2) dA_j dA_i.

Any set obeys reciprocity, A_i F_ij = A_j F_ji, and inside a closed
enclosure each row sums to one. The formulas are those of Incropera (Table
13.2) and Howell's catalog of configuration factors; V-15 checks them against
an independent integration.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

BOX_FACES = ("+x", "-x", "+y", "-y", "+z", "-z")
"""Face order of ``box_view_factors``; "+x" is the face at x = lx, seen from inside."""


def _check_lengths(**lengths: float) -> None:
    for name, value in lengths.items():
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be a positive length, got {value!r}")


def parallel_rectangles(a: float, b: float, c: float) -> float:
    """F between two aligned, directly opposite a x b rectangles at distance c."""
    _check_lengths(a=a, b=b, c=c)
    X, Y = a / c, b / c
    p, q = math.sqrt(1.0 + X * X), math.sqrt(1.0 + Y * Y)
    # ln[(1 + X^2)(1 + Y^2) / (1 + X^2 + Y^2)] written as log1p: for distant
    # plates the ratio is 1 + X^2 Y^2 / ..., and log() of it loses the digits
    # that carry the whole result (F -> X Y / pi for X, Y -> 0).
    s = 0.5 * math.log1p(X * X * Y * Y / (1.0 + X * X + Y * Y))
    s += X * q * math.atan(X / q) + Y * p * math.atan(Y / p)
    s -= X * math.atan(X) + Y * math.atan(Y)
    return 2.0 / (math.pi * X * Y) * s


def perpendicular_rectangles(common: float, own: float, other: float) -> float:
    """F from a common x own rectangle to a common x other rectangle at right
    angles to it, the two sharing the full edge of length ``common``."""
    _check_lengths(common=common, own=own, other=other)
    H, W = other / common, own / common
    H2, W2 = H * H, W * W
    r = math.sqrt(H2 + W2)
    t = W * math.atan(1.0 / W) + H * math.atan(1.0 / H) - r * math.atan(1.0 / r)
    # The three logarithms of the textbook form, each as log1p of (ratio - 1),
    # which stays accurate when a ratio is close to 1.
    g = math.log1p(W2 * H2 / (1.0 + W2 + H2))
    g += W2 * math.log1p(-H2 / ((1.0 + W2) * (W2 + H2)))
    g += H2 * math.log1p(-W2 / ((1.0 + H2) * (H2 + W2)))
    return (t + 0.25 * g) / (math.pi * W)


def box_view_factors(lx: float, ly: float, lz: float) -> NDArray[np.float64]:
    """6 x 6 view factors between the inner sides of a closed lx x ly x lz box.

    Rows and columns in the order of ``BOX_FACES``; face +-x has area ly * lz,
    and so on. The diagonal is zero (flat faces) and each row sums to one.
    """
    _check_lengths(lx=lx, ly=ly, lz=lz)
    size = {"x": lx, "y": ly, "z": lz}
    F = np.zeros((6, 6))
    for i, fi in enumerate(BOX_FACES):
        for j, fj in enumerate(BOX_FACES):
            ai, aj = fi[1], fj[1]
            if ai == aj:
                if fi != fj:  # opposite faces, gap along their own axis
                    u, v = (size[k] for k in "xyz" if k != ai)
                    F[i, j] = parallel_rectangles(u, v, size[ai])
                continue
            # Common edge along the third axis; each face's other side is the
            # length along the other face's normal axis.
            third = next(k for k in "xyz" if k not in (ai, aj))
            F[i, j] = perpendicular_rectangles(size[third], size[aj], size[ai])
    return F
