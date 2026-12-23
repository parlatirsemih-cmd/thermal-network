"""Radiative exchange in an enclosure of grey, diffuse surfaces (D-024).

Radiosity J_i (all radiation leaving surface i, emitted plus reflected):

    J_i = eps_i Eb_i + (1 - eps_i) (sum_j F_ij J_j + F_i,space Eb_space),
    q_i = A_i (J_i - sum_j F_ij J_j - F_i,space Eb_space),

with Eb = sigma T^4 and F_i,space = 1 - sum_j F_ij, the part of i's view
that leaves through openings (deep space, black). The net heats are linear
in Eb, q = K Eb, and K is symmetric with zero row sums, so the solution is
exactly a set of radiative links

    q_i = sum_j sigma R_ij (T_i^4 - T_j^4),   R_ij = -K_ij = A_i script-F_ij

(Hottel's total exchange factor; A_i eps_i B_ij with Gebhart's B). These are
the R of ``Model.add_radiative_link``. Assumptions: grey (eps independent of
wavelength), diffuse emission and reflection, uniform temperature and
radiosity over each surface, transparent medium. eps = 0 is a perfect
reflector (a "reradiating" surface); eps = 1 is black.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from thermal_network._checks import check_area
from thermal_network.model import Model, RadiativeLink

ROW_SUM_TOL = 1e-9
"""Rounding allowed in the row sums of F: a row may exceed one by at most
this, and a row short of one by no more than this counts as closed."""
RECIPROCITY_TOL = 1e-8
"""Largest |A_i F_ij - A_j F_ji| allowed, relative to the larger exchange area in that pair."""


def radiosity_R(
    areas: ArrayLike, emissivities: ArrayLike, F: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exchange factors [m^2] between n grey surfaces, and from each to space.

    Args:
        areas: A_i [m^2], shape (n,), > 0.
        emissivities: eps_i, shape (n,), in [0, 1].
        F: view factors F_ij, shape (n, n), reciprocal (A_i F_ij = A_j F_ji),
            rows summing to at most one; F_ii may be > 0 (concave surfaces).
            Whatever a row lacks to one goes to space.

    Returns:
        R: (n, n), symmetric, zero diagonal, for the links between surfaces.
        R_space: (n,), for the links from each surface to a black space node;
            all zero for a closed enclosure. With all eps = 1, R = A F (off
            the diagonal) and R_space = A (1 - sum_j F_ij). A perfect
            reflector (eps = 0) takes part in the reflections but has no link
            of its own: its row and column of R and its R_space are exactly 0.

    Raises:
        ValueError: If the inputs are malformed, or if some reflectors
            (eps = 0) see only each other: radiation trapped between them can
            be absorbed nowhere, and the radiosity equations are singular.
    """
    A = np.asarray(areas, dtype=np.float64)
    eps = np.asarray(emissivities, dtype=np.float64)
    Fm = np.asarray(F, dtype=np.float64)
    n = A.size
    if A.ndim != 1 or eps.shape != (n,) or Fm.shape != (n, n):
        raise ValueError(
            f"need areas (n,), emissivities (n,), F (n, n); got {A.shape}, {eps.shape}, {Fm.shape}"
        )
    if not (np.all(np.isfinite(A)) and np.all(A > 0.0)):
        raise ValueError("areas must be finite and > 0")
    check_area("the largest area", float(A.max()), 2)
    if not (np.all(np.isfinite(eps)) and np.all((eps >= 0.0) & (eps <= 1.0))):
        raise ValueError("emissivities must be in [0, 1]")
    if not (np.all(np.isfinite(Fm)) and np.all(Fm >= 0.0)):
        raise ValueError("view factors must be finite and >= 0")
    row = Fm.sum(axis=1)
    if np.any(row > 1.0 + ROW_SUM_TOL):
        i = int(np.argmax(row))
        raise ValueError(f"row {i} of F sums to {row[i]!r} > 1")
    AF = A[:, None] * Fm
    # A large, unrelated pair must not hide a missing reverse view on a
    # small surface. Allow a roundoff floor relative to the smaller area.
    floor = 64 * np.finfo(float).eps * np.minimum.outer(A, A)
    if np.any(np.abs(AF - AF.T) > RECIPROCITY_TOL * np.maximum(AF, AF.T) + floor):
        raise ValueError("view factors are not reciprocal (A_i F_ij != A_j F_ji)")
    # Only a real opening goes to space: 1 - row of a closed set is rounding
    # (1e-16), and a link to space would then be required for nothing.
    f_space = np.where(1.0 - row > ROW_SUM_TOL, 1.0 - row, 0.0)

    _check_reflector_groups(Fm, eps)
    if not np.any(eps > 0.0):
        return np.zeros((n, n)), np.zeros(n)  # nothing emits or absorbs
    eye = np.eye(n)
    G = np.linalg.inv(eye - (1.0 - eps)[:, None] * Fm)
    out = A[:, None] * (eye - Fm)  # q = A (I - F) J - A f_space Eb_space
    K = out @ G @ np.diag(eps)
    K_space = out @ G @ ((1.0 - eps) * f_space) - A * f_space
    R = -K
    np.fill_diagonal(R, 0.0)
    R = 0.5 * (R + R.T)  # exact in theory; removes rounding
    R_space = -K_space
    # R_ij = A_i eps_i B_ij is exactly zero for eps_i = 0 (and, by symmetry,
    # eps_j = 0); the computed values are rounding residues (~1e-16 m^2) that
    # would join a reflector to the network.
    mirror = eps == 0.0
    R[mirror, :] = 0.0
    R[:, mirror] = 0.0
    R_space[mirror] = 0.0
    return np.clip(R, 0.0, None), np.clip(R_space, 0.0, None)


def _check_reflector_groups(F: NDArray[np.float64], eps: NDArray[np.float64]) -> None:
    """Raise ValueError for a group of reflectors (eps = 0) whose views stay
    inside the group: no part of them reaches an absorbing surface or space."""
    mirror = np.flatnonzero(eps == 0.0)
    if mirror.size == 0:
        return
    sub = F[np.ix_(mirror, mirror)]
    leaks = 1.0 - sub.sum(axis=1) > ROW_SUM_TOL  # sees something that absorbs
    unseen = set(range(mirror.size))
    while unseen:  # connected groups of reflectors that see each other
        group, stack = set(), [unseen.pop()]
        while stack:
            k = stack.pop()
            group.add(k)
            for j in np.flatnonzero((sub[k] > 0.0) | (sub[:, k] > 0.0)):
                if int(j) in unseen:
                    unseen.discard(int(j))
                    stack.append(int(j))
        if not any(leaks[k] for k in group):
            names = ", ".join(str(int(mirror[k])) for k in sorted(group))
            raise ValueError(
                f"surfaces {names} have eps = 0 and see only each other: radiation "
                "between them can be absorbed nowhere"
            )


def add_enclosure(
    model: Model,
    nodes: Sequence[str],
    areas: ArrayLike,
    emissivities: ArrayLike,
    F: ArrayLike,
    space: str | None = None,
) -> list[RadiativeLink]:
    """Add the radiosity links of an enclosure to ``model``.

    ``nodes[i]`` is the node of surface i. Several surfaces may share a node
    (for example the faces of one isothermal part); the exchange between
    them is then internal to the node and is left out, which is exact, since
    they have the same temperature. Links with R = 0 are skipped. If the
    view factors leave part of a view open, ``space`` names the boundary node
    that receives it. A surface's emission to space through other links (for
    example ``Surface.add_to`` for its outer side) is not affected: this
    covers only the side that faces the enclosure. All names are checked
    before the first link is added, so a failed call leaves the model as it
    was.
    """
    R, R_space = radiosity_R(areas, emissivities, F)
    if len(nodes) != R.shape[0]:
        raise ValueError(f"{len(nodes)} nodes for {R.shape[0]} surfaces")
    for name in [*nodes, *([space] if space is not None else [])]:
        model.index(name)  # KeyError before any link is added
    if space is None and np.any(R_space > 0.0):
        raise ValueError("the view factors leave part of the view open: pass space=")
    # Sum the exchange of all surfaces on the same pair of nodes into one link.
    pairs: dict[tuple[str, str], float] = {}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if R[i, j] > 0.0 and nodes[i] != nodes[j]:
                key = (nodes[i], nodes[j]) if nodes[i] < nodes[j] else (nodes[j], nodes[i])
                pairs[key] = pairs.get(key, 0.0) + float(R[i, j])
        if space is not None and R_space[i] > 0.0 and nodes[i] != space:
            key = (nodes[i], space) if nodes[i] < space else (space, nodes[i])
            pairs[key] = pairs.get(key, 0.0) + float(R_space[i])
    return [model.add_radiative_link(a, b, R_ab) for (a, b), R_ab in pairs.items()]
