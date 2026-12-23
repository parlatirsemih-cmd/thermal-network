"""Interior of the 3U example (D-020). All lengths in m, exchange areas in m²."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from cubesat_3u_data import value
from numpy.typing import NDArray

from thermal_network import Rectangle, box_rectangles, monte_carlo_view_factors, radiosity_R
from thermal_network.view_factors import BOX_FACES

Link = tuple[str, str, float]
Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class Interior:
    names: tuple[str, ...]  # one per rectangle, stack occurs six times
    surfaces: tuple[Rectangle, ...]
    F: Matrix
    links: tuple[Link, ...]


def panel_names(n: int) -> tuple[str, ...]:
    """The +y panel, ordered by x then z for the refinement experiment."""
    if n < 1:
        raise ValueError("n must be positive")
    return ("+y",) if n == 1 else tuple(f"+y[{i},{j}]" for i, j in product(range(n), repeat=2))


def _symmetrise(F: Matrix, n: int) -> Matrix:
    """Average over isometries of this particular mesh, before assigning loads."""
    # The first six entries of the unsplit mesh and the last six are both
    # in BOX_FACES order. Only x and z flips preserve a refined +y face.
    total = np.zeros_like(F)
    count = 0
    for flip_x, flip_y, flip_z, swap_yz in product((False, True), repeat=4):
        if n > 1 and (flip_y or swap_yz):
            continue
        x, y, z = [0, 1], [2, 3], [4, 5]
        if flip_x:
            x.reverse()
        if flip_y:
            y.reverse()
        if flip_z:
            z.reverse()
        if swap_yz:
            y, z = z, y
        p = x + y + z
        shell = p
        if n > 1:
            grid = np.arange(2, 2 + n * n).reshape(n, n)
            if flip_x:
                grid = grid[::-1, :]
            if flip_z:
                grid = grid[:, ::-1]
            shell = x + grid.ravel().tolist() + [i + n * n - 1 for i in p[3:]]
        idx = shell + [len(shell) + i for i in p]
        total += F[np.ix_(idx, idx)]
        count += 1
    return total / count


def interior(
    n: int = 1, *, rays: int = 200_000, seed: int = 2026, eps: float | None = None
) -> Interior:
    """Cache by physical inputs and sampling settings across all orbit solves."""
    return _assemble(
        value("length"),
        value("width"),
        value("stack_length"),
        value("stack_size"),
        value("inner_eps") if eps is None else eps,
        n,
        rays,
        seed,
    )


@lru_cache(maxsize=8)
def _views(
    L: float, W: float, length: float, size: float, n: int, rays: int, seed: int
) -> tuple[tuple[str, ...], tuple[Rectangle, ...], Matrix]:
    """Surfaces and view factors. They do not depend on the emittance."""
    if not (0 < length < L and 0 < size < W):
        raise ValueError("stack must fit strictly inside the shell")
    names = (*BOX_FACES[:2], *panel_names(n), *BOX_FACES[3:], *("stack",) * 6)
    shell = box_rectangles(L, W, W)
    if n > 1:
        dx, dz = L / n, W / n
        shell[2:3] = [
            Rectangle((i * dx, W, j * dz), (dx, 0.0, 0.0), (0.0, 0.0, dz))
            for i, j in product(range(n), repeat=2)
        ]
    # Swap u and v so the convex, opaque stack emits outwards.
    a, b = (L - length) / 2, (W - size) / 2
    for face in box_rectangles(length, size, size):
        x, y, z = face.origin
        shell.append(Rectangle((x + a, y + b, z + b), face.v, face.u))
    F = monte_carlo_view_factors(shell, rays, seed=seed, enforce="closed")
    F = _symmetrise(F, n)
    F.setflags(write=False)
    return names, tuple(shell), F


@lru_cache(maxsize=8)
def _assemble(
    L: float, W: float, length: float, size: float, eps: float, n: int, rays: int, seed: int
) -> Interior:
    names, shell, F = _views(L, W, length, size, n, rays, seed)
    areas = [f.area for f in shell]
    R, escape = radiosity_R(areas, np.full(len(names), eps), F)
    if np.any(escape):
        raise RuntimeError("interior has a radiative path to space")
    # Stack faces have a common temperature but generally different irradiation.
    # Combine their powers only after solving for every surface's radiosity.
    nodes = (*names[:-6], "stack")
    incidence = np.equal.outer(names, nodes).astype(float)
    links_R = incidence.T @ R @ incidence
    links = tuple(
        (name, nodes[j], float(links_R[i, j]))
        for i, name in enumerate(nodes)
        for j in range(i + 1, len(nodes))
        if links_R[i, j] > 0
    )
    return Interior(names, shell, F, links)
