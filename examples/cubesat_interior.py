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
    names: tuple[str, ...]  # one per rectangle, a node can own several
    surfaces: tuple[Rectangle, ...]
    F: Matrix
    links: tuple[Link, ...]


def panel_names(n: int) -> tuple[str, ...]:
    """The +y panel, ordered by x then z for the refinement experiment."""
    if n < 1:
        raise ValueError("n must be positive")
    return ("+y",) if n == 1 else tuple(f"+y[{i},{j}]" for i, j in product(range(n), repeat=2))


def _symmetrise(F: Matrix, n: int, lengths: tuple[float, ...]) -> Matrix:
    """Average over isometries of this particular mesh, before assigning loads."""
    # The unsplit shell is in BOX_FACES order. The stack follows with its two
    # ends and then four sides per unit. Only x and z flips preserve a refined
    # +y face, and an x flip needs a stack that is its own mirror image.
    total = np.zeros_like(F)
    count = 0
    for flip_x, flip_y, flip_z, swap_yz in product((False, True), repeat=4):
        if (n > 1 and (flip_y or swap_yz)) or (flip_x and lengths != lengths[::-1]):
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
        order = range(len(lengths))[:: -1 if flip_x else 1]
        stack = x + [4 * unit + side for unit in order for side in p[2:]]
        idx = shell + [len(shell) + i for i in stack]
        total += F[np.ix_(idx, idx)]
        count += 1
    return total / count


def interior(
    n: int = 1,
    *,
    rays: int = 200_000,
    seed: int = 2026,
    eps: float | None = None,
    units: tuple[tuple[str, float], ...] | None = None,
    own_eps: dict[str, float] | None = None,
) -> Interior:
    """Cache by physical inputs and sampling settings across all orbit solves.

    units splits the stack along x into nodes with (name, length), from -x to
    +x. They have to add up to the stack's length. Default: one node "stack".
    own_eps gives single nodes an emittance other than eps.
    """
    units = units or (("stack", value("stack_length")),)
    if abs(sum(length for _, length in units) - value("stack_length")) > 1e-9:
        raise ValueError("the units must add up to the length of the stack")
    return _assemble(
        value("length"),
        value("width"),
        units,
        value("stack_size"),
        value("inner_eps") if eps is None else eps,
        tuple(sorted((own_eps or {}).items())),
        n,
        rays,
        seed,
    )


@lru_cache(maxsize=8)
def _views(
    L: float,
    W: float,
    units: tuple[tuple[str, float], ...],
    size: float,
    n: int,
    rays: int,
    seed: int,
) -> tuple[tuple[str, ...], tuple[Rectangle, ...], Matrix]:
    """Surfaces and view factors. They do not depend on the emittance."""
    lengths = tuple(length for _, length in units)
    length = sum(lengths)
    if not (min(lengths) > 0 and length < L and 0 < size < W):
        raise ValueError("stack must fit strictly inside the shell")
    sides = [name for name, _ in units for _ in range(4)]
    names = (*BOX_FACES[:2], *panel_names(n), *BOX_FACES[3:], units[-1][0], units[0][0], *sides)
    shell = box_rectangles(L, W, W)
    if n > 1:
        dx, dz = L / n, W / n
        shell[2:3] = [
            Rectangle((i * dx, W, j * dz), (dx, 0.0, 0.0), (0.0, 0.0, dz))
            for i, j in product(range(n), repeat=2)
        ]
    # Swap u and v so the convex, opaque stack emits outwards.
    a, b = (L - length) / 2, (W - size) / 2
    faces = [(face, 0.0) for face in box_rectangles(length, size, size)[:2]]
    for i, part in enumerate(lengths):
        faces += [(face, sum(lengths[:i])) for face in box_rectangles(part, size, size)[2:]]
    for face, start in faces:
        x, y, z = face.origin
        shell.append(Rectangle((x + a + start, y + b, z + b), face.v, face.u))
    F = monte_carlo_view_factors(shell, rays, seed=seed, enforce="closed")
    F = _symmetrise(F, n, lengths)
    F.setflags(write=False)
    return names, tuple(shell), F


@lru_cache(maxsize=8)
def _assemble(
    L: float,
    W: float,
    units: tuple[tuple[str, float], ...],
    size: float,
    eps: float,
    own_eps: tuple[tuple[str, float], ...],
    n: int,
    rays: int,
    seed: int,
) -> Interior:
    names, shell, F = _views(L, W, units, size, n, rays, seed)
    areas = [f.area for f in shell]
    own = dict(own_eps)
    R, escape = radiosity_R(areas, np.array([own.get(name, eps) for name in names]), F)
    if np.any(escape):
        raise RuntimeError("interior has a radiative path to space")
    # The faces of a unit have a common temperature but generally different
    # irradiation. Combine their powers only after solving for every radiosity.
    nodes = tuple(dict.fromkeys(names[: 5 + n * n])) + tuple(name for name, _ in units)
    incidence = np.equal.outer(names, nodes).astype(float)
    links_R = incidence.T @ R @ incidence
    links = tuple(
        (name, nodes[j], float(links_R[i, j]))
        for i, name in enumerate(nodes)
        for j in range(i + 1, len(nodes))
        if links_R[i, j] > 0
    )
    return Interior(names, shell, F, links)
