"""Orbital heat loads on external surfaces: direct solar and Earth IR (D-015).

Local frame of a nadir-pointing spacecraft (right-handed, rotates with the
orbit):

- x: ram, the direction of motion, v_hat = z_orbit x r_hat;
- y: orbit normal, along the orbital angular momentum (z of the orbit frame);
- z: zenith, away from the Earth, r_hat.

A surface normal is given in this frame, e.g. (0, 0, -1) faces the Earth and
(1, 0, 0) faces forward. Surfaces are fixed in this frame (nadir pointing).

Loads on a surface of area A, solar absorptivity alpha and IR emissivity eps:

- direct solar: alpha * S * A * max(0, n . s), zero in the Earth's shadow;
- Earth IR: eps * q_IR * A * F_E, with F_E the view factor from the surface to
  the Earth (a sphere of radius R_E emitting q_IR uniformly).

The surface emits to deep space through a radiative link R = eps * A, created
by ``Surface.add_to`` so that eps and A are defined in one place. Albedo is
not included yet.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from thermal_network.loads import LoadTable
from thermal_network.model import Model, RadiativeLink
from thermal_network.orbit import EARTH_RADIUS, CircularOrbit


@dataclass(frozen=True)
class Environment:
    """Environmental fluxes [W/m^2]. No defaults: values depend on the season
    and the hot or cold case, and must come from a cited source.

    Attributes:
        solar_flux: Direct solar flux S at the Earth's distance.
        earth_ir: Earth IR flux q_IR, emitted uniformly from a sphere of radius R_E.
    """

    solar_flux: float
    earth_ir: float

    def __post_init__(self) -> None:
        for name in ("solar_flux", "earth_ir"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0 W/m^2, got {value!r}")


@dataclass(frozen=True)
class Surface:
    """An external flat surface of a node.

    Attributes:
        node: Name of the diffusion node the surface belongs to.
        area: Area [m^2], > 0.
        absorptivity: Solar absorptivity alpha, in [0, 1].
        emissivity: IR emissivity eps, in [0, 1]; also its IR absorptivity.
        normal: Outward normal in the local frame (ram, orbit normal, zenith);
            normalised on creation.
    """

    node: str
    area: float
    absorptivity: float
    emissivity: float
    normal: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.area) and self.area > 0.0):
            raise ValueError(f"area of {self.node!r} must be finite and > 0, got {self.area!r}")
        for name in ("absorptivity", "emissivity"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"{name} of {self.node!r} must be in [0, 1], got {value!r}")
        n = np.asarray(self.normal, dtype=np.float64)
        length = float(np.linalg.norm(n))
        if n.shape != (3,) or not np.all(np.isfinite(n)) or length == 0.0:
            raise ValueError(f"normal of {self.node!r} must be a non-zero 3-vector")
        object.__setattr__(self, "normal", tuple(float(c) for c in n / length))

    def add_to(self, model: Model, space: str = "space") -> RadiativeLink:
        """Add this surface's emission to deep space: R = eps * A to ``space``."""
        return model.add_radiative_link(self.node, space, R=self.emissivity * self.area)


def earth_view_factor(gamma: ArrayLike, H: float) -> NDArray[np.float64]:
    """View factor from a small flat surface to a sphere.

    Args:
        gamma: Angle [rad] between the surface normal and the direction to the
            sphere's centre (0 = facing the centre).
        H: Distance to the centre divided by the sphere radius, > 1.

    Closed form for an arbitrarily oriented planar element (Howell's catalog of
    configuration factors, B-43; Cunningham 1961). Verified against numerical
    integration over the visible cap (V-10).
    """
    if not H > 1.0:
        raise ValueError(f"H must be > 1, got {H!r}")
    g = np.atleast_1d(np.asarray(gamma, dtype=np.float64))
    phi = math.asin(1.0 / H)
    x = math.sqrt(H * H - 1.0)
    full = g <= math.pi / 2 - phi  # the whole visible cap is in front of the surface
    none = g >= math.pi / 2 + phi
    out = np.where(full, np.cos(g) / H**2, 0.0)
    part = ~full & ~none
    if part.any():
        gp = g[part]
        y = -x / np.tan(gp)
        s = np.sqrt(1.0 - y * y)
        out[part] = (np.cos(gp) * np.arccos(y) - x * np.sin(gp) * s) / (math.pi * H**2) + np.arctan(
            np.sin(gp) * s / x
        ) / math.pi
    return np.asarray(out, dtype=np.float64)


def local_frame(orbit: CircularOrbit, t: ArrayLike) -> NDArray[np.float64]:
    """Axes of the local frame in orbit-frame components, shape (len(t), 3, 3).

    ``frame[k, :, j]`` is axis j (0 ram, 1 orbit normal, 2 zenith) at time t[k].
    """
    r = orbit.position(t)
    y = np.broadcast_to(np.array([0.0, 0.0, 1.0]), r.shape)
    x = np.cross(y, r)
    return np.stack([x, y, r], axis=2)


def orbital_loads(
    orbit: CircularOrbit,
    surfaces: Sequence[Surface],
    environment: Environment,
    t_end: float,
    max_dt: float = 30.0,
) -> LoadTable:
    """Direct solar and Earth IR loads on the surfaces, as a ``LoadTable``.

    Sampled at most ``max_dt`` apart (the piecewise-linear error of a cosine is
    about (omega max_dt)^2 / 8, 1.4e-4 at 30 s for a 90 min orbit), plus the
    exact eclipse entries and exits (jumps) and the times where a surface's
    solar incidence crosses zero (kinks). Loads of surfaces on the same node add.
    """
    if not surfaces:
        raise ValueError("need at least one surface")
    if not (math.isfinite(t_end) and t_end > 0.0):
        raise ValueError(f"t_end must be finite and > 0, got {t_end!r}")
    if not (math.isfinite(max_dt) and max_dt > 0.0):
        raise ValueError(f"max_dt must be finite and > 0, got {max_dt!r}")

    n_grid = max(1, math.ceil(t_end / max_dt))
    grid = np.linspace(0.0, t_end, n_grid + 1)
    kinks = [_incidence_zero_crossings(orbit, s, grid) for s in surfaces]
    eclipses = orbit.eclipse_intervals(t_end)
    jumps = np.array([t for interval in eclipses for t in interval if 0.0 < t < t_end])
    times = np.unique(np.concatenate([grid, *kinks, jumps]))

    # Each time is one row, except a jump time, which is two rows: the value
    # just before and just after. The shadow state of every row comes from the
    # eclipse intervals alone, never from in_shadow: at an exact eclipse edge
    # in_shadow can go either way by rounding. A time inside or on the edge of
    # an interval is dark. At t = 0 this gives the value just after the start
    # (an interval starting at 0 is dark from 0 on), and at t_end the value
    # just before the end (an interval starting at t_end was dropped).
    entries = {a for a, _ in eclipses}
    jump_set = set(jumps.tolist())
    rows_t: list[float] = []
    rows_lit: list[bool] = []
    for t in times.tolist():
        if t in jump_set:
            entering = t in entries
            rows_t += [t, t]
            rows_lit += [entering, not entering]  # entry: lit -> dark; exit: dark -> lit
        else:
            rows_t.append(t)
            rows_lit.append(not any(a <= t <= b for a, b in eclipses))
    t_rows = np.array(rows_t)
    lit_rows = np.array(rows_lit, dtype=np.float64)

    frame = local_frame(orbit, t_rows)
    s = orbit.sun_direction()
    H = orbit.radius / EARTH_RADIUS
    loads: dict[str, NDArray[np.float64]] = {}
    for surf in surfaces:
        n_orbit = frame @ np.asarray(surf.normal)
        cos_sun = np.clip(n_orbit @ s, 0.0, None)
        solar = surf.absorptivity * environment.solar_flux * surf.area * cos_sun * lit_rows
        # Nadir pointing: the angle between the normal and the direction to
        # the Earth's centre (0, 0, -1) is fixed, so the IR load is constant.
        gamma = math.acos(max(-1.0, min(1.0, -surf.normal[2])))
        F = float(earth_view_factor(gamma, H)[0])
        ir = surf.emissivity * environment.earth_ir * surf.area * F
        total = loads.get(surf.node, np.zeros(t_rows.size))
        loads[surf.node] = total + solar + ir
    return LoadTable(t_rows, loads)


def _incidence_zero_crossings(
    orbit: CircularOrbit, surf: Surface, grid: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Times where n . s changes sign (a kink in the solar load), by bisection."""
    s = orbit.sun_direction()
    n = np.asarray(surf.normal)

    def cos_sun(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(local_frame(orbit, t) @ n @ s, dtype=np.float64)

    values = cos_sun(grid)
    idx = np.flatnonzero(np.sign(values[:-1]) * np.sign(values[1:]) < 0)
    lo, hi = grid[idx].copy(), grid[idx + 1].copy()
    v_lo = values[idx]
    for _ in range(60):  # bisection to ~1e-18 of the step
        mid = 0.5 * (lo + hi)
        v_mid = cos_sun(mid)
        same = np.sign(v_mid) == np.sign(v_lo)
        lo, v_lo = np.where(same, mid, lo), np.where(same, v_mid, v_lo)
        hi = np.where(same, hi, mid)
    return np.asarray(0.5 * (lo + hi), dtype=np.float64)
