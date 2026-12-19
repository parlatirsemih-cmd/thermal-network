"""View factors between flat rectangles, in closed form (D-023).

F_ij is the fraction of the diffuse radiation leaving surface i that reaches
surface j directly:

    F_ij = 1 / A_i * int_Ai int_Aj cos(th_i) cos(th_j) / (pi r^2) dA_j dA_i.

For reciprocal visibility A_i F_ij = A_j F_ji. Inside a closed enclosure
each row sums to one. The formulas are those of Incropera (Table
13.2) and Howell's catalog of configuration factors; V-15 checks them against
an independent integration. ``monte_carlo_view_factors`` estimates F for any
set of flat rectangles by ray tracing (V-17), with optional least-squares
correction for closure and reciprocity (V-19).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from thermal_network._enforcement import enforce as _enforce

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


# --- Monte Carlo ray tracing --------------------------------------------------


@dataclass(frozen=True)
class Rectangle:
    """Flat parallelogram origin + s u + t v, s and t in [0, 1] (a rectangle
    when u is at right angles to v). One-sided: it emits from, and stops
    rays on, its front side only, the side of the normal u x v; from behind
    it is transparent. Model a thin plate as two rectangles back to back.
    Coordinates in m."""

    origin: tuple[float, float, float]
    u: tuple[float, float, float]
    v: tuple[float, float, float]

    def __post_init__(self) -> None:
        values = np.array([self.origin, self.u, self.v], dtype=np.float64)
        if values.shape != (3, 3) or not np.all(np.isfinite(values)):
            raise ValueError("origin, u and v must be three finite 3-vectors")
        area = self.area
        if not math.isfinite(area) or area <= 0.0:
            raise ValueError("u and v must span a finite, non-zero area")

    @property
    def area(self) -> float:
        """Area [m^2]."""
        return float(np.linalg.norm(np.cross(self.u, self.v)))

    @property
    def normal(self) -> NDArray[np.float64]:
        """Unit normal of the front side, along u x v."""
        c = np.cross(self.u, self.v)
        return np.asarray(c / np.linalg.norm(c), dtype=np.float64)


def box_rectangles(lx: float, ly: float, lz: float) -> list[Rectangle]:
    """Inner faces of the box [0, lx] x [0, ly] x [0, lz], normals pointing
    inwards, in the order of ``BOX_FACES``."""
    _check_lengths(lx=lx, ly=ly, lz=lz)
    X, Y, Z = (lx, 0.0, 0.0), (0.0, ly, 0.0), (0.0, 0.0, lz)
    zero = (0.0, 0.0, 0.0)
    # (origin, u, v) with u x v pointing into the box
    return [
        Rectangle(X, Z, Y),  # +x at x = lx, normal -x
        Rectangle(zero, Y, Z),  # -x at x = 0, normal +x
        Rectangle(Y, X, Z),  # +y at y = ly, normal -y
        Rectangle(zero, Z, X),  # -y at y = 0, normal +y
        Rectangle(Z, Y, X),  # +z at z = lz, normal -z
        Rectangle(zero, X, Y),  # -z at z = 0, normal +z
    ]


def _align_closed_edges(
    origins: NDArray[np.float64],
    us: NDArray[np.float64],
    vs: NDArray[np.float64],
    tolerance: NDArray[np.float64],
) -> None:
    """Align full shared edges lost to rounding in distant world coordinates.

    Compare both endpoints in the original centred geometry. Propagate a
    common corner from one face to the next without changing edge vectors,
    areas, normals or the ray hit test.
    """
    offsets = np.stack([np.zeros_like(us), us, us + vs, vs], axis=1)
    vertices = origins[:, None, :] + offsets
    unseen = set(range(len(origins)))
    while unseen:
        stack = [unseen.pop()]
        while stack:
            i = stack.pop()
            for j in sorted(unseen):
                delta = vertices[i, :, None, :] - vertices[j, None, :, :]
                same = np.all(np.abs(delta) <= tolerance, axis=2)
                # The next corner on i must match an adjacent corner on j.
                following = np.roll(same, -1, axis=0)
                shared = same & (np.roll(following, 1, axis=1) | np.roll(following, -1, axis=1))
                if shared.any():
                    a, b = np.argwhere(shared)[0]
                    origins[j] = origins[i] + offsets[i, a] - offsets[j, b]
                    unseen.remove(j)
                    stack.append(j)


def monte_carlo_view_factors(
    surfaces: Sequence[Rectangle],
    n_rays: int,
    seed: int = 0,
    chunk: int = 200_000,
    *,
    enforce: Literal["closed", "open"] | None = None,
) -> NDArray[np.float64]:
    """View factors by Monte Carlo ray tracing (D-025).

    From each surface, ``n_rays`` rays start at uniformly random points and
    leave in cosine-weighted (diffuse) directions; F_ij is the fraction whose
    nearest front-side hit is surface j. Surfaces in the way shadow each
    other. Rays that hit nothing leave to space, so a row sums to less than
    one for an open scene. Flat surfaces do not see themselves (F_ii = 0).

    Each raw fraction has binomial standard error sqrt(F (1 - F) / n_rays).
    It does not satisfy A_i F_ij = A_j F_ji exactly. The same ``seed`` and
    ``chunk`` give the same result; another ``chunk`` draws the random numbers
    in another order.

    Set ``enforce="closed"`` for a sealed enclosure or ``enforce="open"``
    to include sampled escapes in the fit (D-028). Both modes return an
    n x n matrix for ``radiosity_R``, with reciprocal, non-negative factors
    and a zero diagonal. Each row's deficit is its corrected view to space.
    The least-squares objective uses exchange areas, including the escape
    column. Pairs with no hits in either direction and openings with no
    observed escapes stay zero. Use enough rays to resolve small openings.

    A ray passing through a transparent back before hitting a front would
    be blocked on its reverse path. Both modes reject such a trace. Use two
    back-to-back rectangles for an opaque screen. A closed scene also rejects
    any escape. The default None returns the unmodified one-sided trace.

    Prefer local body coordinates in metres. In distant frames closed mode
    aligns full shared edges within four coordinate spacings per axis,
    capped at 1e-7 of the narrowest face width. Gaps near this scale are
    ambiguous. Use local coordinates to resolve them.
    """
    if enforce not in (None, "open", "closed"):
        raise ValueError("enforce must be 'open', 'closed' or None")
    for name, count in (("n_rays", n_rays), ("chunk", chunk)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    n = len(surfaces)
    if n == 0:
        raise ValueError("need at least one surface")
    origins = np.array([s.origin for s in surfaces], dtype=np.float64)
    # Trace in a frame at the scene's own centre: the result must not depend
    # on where the scene sits (an Earth-centred frame puts it 6.8e6 m away),
    # and the hit threshold below must follow the scene's size.
    extent = np.max(np.abs(origins), axis=0)
    origins -= origins.mean(axis=0)
    us = np.array([s.u for s in surfaces], dtype=np.float64)
    vs = np.array([s.v for s in surfaces], dtype=np.float64)
    normals = np.array([s.normal for s in surfaces])
    # Dual vectors: for a point q in the plane of j, (q - o_j) . du_j = s
    # and (q - o_j) . dv_j = t.
    scale = np.einsum("kj,kj->k", np.cross(us, vs), normals)
    du = np.cross(vs, normals) / scale[:, None]
    dv = np.cross(normals, us) / scale[:, None]
    size = float(np.abs(np.concatenate([origins, us, vs])).max())
    if enforce == "closed" and extent.max() > 16 * size:
        # The dual vector lengths are the reciprocals of the face widths.
        width = 1.0 / max(np.linalg.norm(du, axis=1).max(), np.linalg.norm(dv, axis=1).max())
        spacing = np.spacing(np.maximum(extent, size))
        _align_closed_edges(origins, us, vs, np.minimum(4 * spacing, 1e-7 * width))
    t_min = 1e-9 * size  # a ray must travel further than this to hit (local size)

    rng = np.random.default_rng(seed)
    F = np.zeros((n, n))
    escape = np.zeros(n)
    for i in range(n):
        u_hat = us[i] / np.linalg.norm(us[i])
        w_hat = np.cross(normals[i], u_hat)
        counts = np.zeros(n + 1, dtype=np.int64)  # last bin: escaped
        done = 0
        while done < n_rays:
            m = min(chunk, n_rays - done)
            s, t, xi1, xi2 = rng.random((4, m))
            p = origins[i] + s[:, None] * us[i] + t[:, None] * vs[i]
            sin_th, cos_th, phi = np.sqrt(xi1), np.sqrt(1.0 - xi1), 2.0 * np.pi * xi2
            d = (
                (sin_th * np.cos(phi))[:, None] * u_hat
                + (sin_th * np.sin(phi))[:, None] * w_hat
                + cos_th[:, None] * normals[i]
            )
            nearest = np.full(m, np.inf)
            hit = np.full(m, n)
            back = np.full(m, np.inf) if enforce is not None else None
            for j in range(n):
                if j == i:
                    continue
                denom = d @ normals[j]
                front = denom < 0.0
                with np.errstate(divide="ignore", invalid="ignore"):
                    dist = ((origins[j] - p) @ normals[j]) / denom
                q = p + dist[:, None] * d - origins[j]
                a, b = q @ du[j], q @ dv[j]
                inside = (a >= 0.0) & (a <= 1.0) & (b >= 0.0) & (b <= 1.0)
                inside &= dist > t_min
                if back is not None:
                    np.minimum(back, dist, out=back, where=inside & (denom > 0.0))
                ok = inside & front & (dist < nearest)
                nearest[ok] = dist[ok]
                hit[ok] = j
            if back is not None:
                # A coincident front and back are the two sides of one plate.
                blocked = (hit < n) & (back + t_min < nearest)
                if np.any(blocked):
                    target = hit[np.argmax(blocked)]
                    raise ValueError(
                        f"non-reciprocal visibility from surface {i} to {target}: "
                        "a ray crossed a back face first. Model opaque screens on both sides"
                    )
            counts += np.bincount(hit, minlength=n + 1)
            done += m
        if enforce == "closed" and counts[n]:
            raise ValueError(
                f"{counts[n]} rays escaped from surface {i} in a closed scene: "
                "check openings and surface normals"
            )
        F[i] = counts[:n] / n_rays
        escape[i] = counts[n] / n_rays
    if enforce is None:
        return F
    return _enforce(np.array([s.area for s in surfaces]), F, escape)
