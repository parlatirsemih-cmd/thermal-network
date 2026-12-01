"""Orbital heat loads on external surfaces: solar, albedo, Earth IR (D-015, D-016).

Local frame of a nadir-pointing spacecraft (right-handed, rotates with the
orbit):

- x: ram, the direction of motion, v_hat = z_orbit x r_hat;
- y: orbit normal, along the orbital angular momentum (z of the orbit frame);
- z: zenith, away from the Earth, r_hat.

A surface normal is given in this frame, e.g. (0, 0, -1) faces the Earth and
(1, 0, 0) faces forward. Surfaces are fixed in this frame (nadir pointing).

Loads on a surface of area A, solar absorptivity alpha and IR emissivity eps:

- direct solar: alpha * S * A * max(0, n . s), zero in the Earth's shadow;
- albedo: alpha * a * S * A * F_a, with F_a the albedo factor of a Lambertian
  source sphere of uniform albedo a (``albedo_view_factor``); optionally a
  depends on the solar zenith angle (``sza_correction``, D-017);
- Earth IR: eps * q_IR * A * F_E, with F_E the view factor from the surface to
  the source sphere, which emits q_IR uniformly.

The source sphere of albedo and Earth IR has radius R_E + source_altitude
(30 km for the NASA data of D-017, "top of atmosphere"); the Earth's shadow
stays a cylinder of radius R_E (D-014).

The surface emits to deep space through a radiative link R = eps * A, created
by ``Surface.add_to`` so that eps and A are defined in one place.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from thermal_network.loads import LoadTable
from thermal_network.model import Model, RadiativeLink
from thermal_network.orbit import EARTH_RADIUS, CircularOrbit

ALBEDO_GRID = (128, 256)  # (polar, azimuth) points on the visible cap, fixed by V-12
ALBEDO_CHUNK = 256  # table rows per block in the exact albedo sum (memory bound)
# Albedo correction for the solar zenith angle, c = C4 z^4 + C3 z^3 + C2 z^2 + C1 z
# with z in degrees (Anderson, Justus, Batts 2001, NASA/TM-2001-211221, 4.2.1).
SZA_COEFFICIENTS = (4.9115e-9, 6.0372e-8, -2.1793e-5, 1.3798e-3)  # C4, C3, C2, C1
SZA_CLIP_DEG = 90.0  # the fit used data with SZA <= 65 deg; beyond 90 deg it diverges
AlbedoModel = Literal["exact", "simple"]


@dataclass(frozen=True)
class Environment:
    """Orbital environment. No defaults: values depend on the season and the
    hot or cold case, and must come from a cited source.

    Attributes:
        solar_flux: Direct solar flux S at the Earth's distance [W/m^2].
        earth_ir: Earth IR flux q_IR, emitted uniformly from a sphere of radius
            R_E [W/m^2].
        albedo: Albedo a of a Lambertian, uniformly reflecting Earth, in [0, 1].
            With ``sza_correction`` this is the value at zero solar zenith
            angle. A published value may have been derived for a specific
            albedo model; check what the source assumes (D-016, D-017).
        source_altitude: Height [m] of the source sphere of albedo and Earth
            IR above R_E, >= 0. 0 is the Earth's surface; the NASA data of
            D-017 are referenced to 30 km.
        sza_correction: If True, the albedo at a table row is
            a + c(min(theta_ss, 90 deg)), with c the polynomial of D-017 and
            theta_ss the solar zenith angle at the satellite.
    """

    solar_flux: float
    earth_ir: float
    albedo: float
    source_altitude: float
    sza_correction: bool = False

    def __post_init__(self) -> None:
        for name in ("solar_flux", "earth_ir"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0 W/m^2, got {value!r}")
        if not (math.isfinite(self.albedo) and 0.0 <= self.albedo <= 1.0):
            raise ValueError(f"albedo must be in [0, 1], got {self.albedo!r}")
        if not (math.isfinite(self.source_altitude) and self.source_altitude >= 0.0):
            raise ValueError(
                f"source_altitude must be finite and >= 0 m, got {self.source_altitude!r}"
            )
        if self.sza_correction:
            top = self.albedo + float(sza_albedo_correction(SZA_CLIP_DEG)[0])
            if top > 1.0:
                raise ValueError(
                    f"albedo {self.albedo!r} + SZA correction at 90 deg = {top:.3f} > 1"
                )


def sza_albedo_correction(theta_ss_deg: ArrayLike) -> NDArray[np.float64]:
    """Albedo correction c(theta_ss) of D-017, with theta_ss clipped to [0, 90] deg."""
    z = np.clip(np.atleast_1d(np.asarray(theta_ss_deg, dtype=np.float64)), 0.0, SZA_CLIP_DEG)
    C4, C3, C2, C1 = SZA_COEFFICIENTS
    return np.asarray(((C4 * z + C3) * z + C2) * z * z + C1 * z, dtype=np.float64)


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


def albedo_view_factor(
    sun_local: ArrayLike,
    normals: ArrayLike,
    H: float,
    model: AlbedoModel = "exact",
) -> NDArray[np.float64]:
    """Albedo factor F_a of flat surfaces, shape (n_times, n_normals).

    The albedo load is alpha * a * S * A * F_a, for a Lambertian Earth of
    uniform albedo a. Directions are in the local frame (D-015).

    Args:
        sun_local: Sun direction(s) in the local frame, shape (3,) or (n, 3).
        normals: Surface normal(s) in the local frame, shape (3,) or (k, 3).
        H: Orbit radius divided by the Earth radius, > 1.
        model: "exact": integral over the visible cap,

                F_a = (1/pi) * int max(0, P . s) cos(th_s) cos(th_e) / d^2 dA,

            on ``ALBEDO_GRID`` points (V-12). The geometry part is fixed in
            the local frame and computed once; only the sunlit weight
            max(0, P . s) changes with time.
            "simple": F_E(gamma) * max(0, cos theta_ss), with theta_ss the
            angle between the zenith and the Sun. Ignores which way a tilted
            surface faces (D-016); kept for hand checks and literature data.
    """
    if not H > 1.0:
        raise ValueError(f"H must be > 1, got {H!r}")
    s = np.atleast_2d(np.asarray(sun_local, dtype=np.float64))
    n = np.atleast_2d(np.asarray(normals, dtype=np.float64))
    if s.shape[1] != 3 or n.shape[1] != 3:
        raise ValueError("sun_local and normals must have 3 components")
    if model == "simple":
        gamma = np.arccos(np.clip(-n[:, 2], -1.0, 1.0))
        return np.clip(s[:, 2:3], 0.0, None) * earth_view_factor(gamma, H)[None, :]
    if model != "exact":
        raise ValueError(f"albedo model must be 'exact' or 'simple', got {model!r}")
    points, geometry = _cap_geometry(n, H)
    out = np.empty((s.shape[0], n.shape[0]))
    for start in range(0, s.shape[0], ALBEDO_CHUNK):  # bounded memory for long tables
        block = s[start : start + ALBEDO_CHUNK]
        out[start : start + ALBEDO_CHUNK] = np.clip(block @ points.T, 0.0, None) @ geometry
    return out


def _cap_geometry(
    normals: NDArray[np.float64], H: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Points P on the visible cap (unit sphere, satellite at (0, 0, H)) and
    the geometry weights (1/pi) cos(th_s) cos(th_e) / d^2 dA, shape (m, k).
    Gauss-Legendre in the polar angle from the sub-satellite point, midpoint
    rule in the azimuth. Points no surface sees are dropped."""
    n_psi, n_phi = ALBEDO_GRID
    psi_max = math.acos(1.0 / H)
    xg, wg = np.polynomial.legendre.leggauss(n_psi)
    psi = 0.5 * psi_max * (xg + 1.0)
    w_psi = 0.5 * psi_max * wg
    phi = (np.arange(n_phi) + 0.5) * 2.0 * math.pi / n_phi
    PS, PH = np.meshgrid(psi, phi, indexing="ij")
    P = np.stack([np.sin(PS) * np.cos(PH), np.sin(PS) * np.sin(PH), np.cos(PS)], axis=-1)
    P = P.reshape(-1, 3)
    dA = (np.sin(PS) * w_psi[:, None]).reshape(-1) * (2.0 * math.pi / n_phi)
    d = P - np.array([0.0, 0.0, H])
    dist = np.linalg.norm(d, axis=1)
    cos_e = np.clip(-np.sum(P * d, axis=1) / dist, 0.0, None)
    cos_s = np.clip((d @ normals.T) / dist[:, None], 0.0, None)
    geometry = cos_s * (dA * cos_e / (math.pi * dist**2))[:, None]
    seen = geometry.any(axis=1)
    return P[seen], geometry[seen]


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
    albedo: AlbedoModel = "exact",
) -> LoadTable:
    """Direct solar, albedo and Earth IR loads on the surfaces, as a ``LoadTable``.

    Sampled at most ``max_dt`` apart (the piecewise-linear error of a cosine is
    about (omega max_dt)^2 / 8, 1.4e-4 at 30 s for a 90 min orbit), plus the
    exact eclipse entries and exits (jumps) and the times where a surface's
    solar incidence crosses zero (kinks). With ``albedo="simple"`` also the
    times where theta_ss crosses 90 deg (the simple albedo has a kink there;
    the exact one goes smoothly to zero). Loads of surfaces on the same node add.
    """
    if not surfaces:
        raise ValueError("need at least one surface")
    if not (math.isfinite(t_end) and t_end > 0.0):
        raise ValueError(f"t_end must be finite and > 0, got {t_end!r}")
    if not (math.isfinite(max_dt) and max_dt > 0.0):
        raise ValueError(f"max_dt must be finite and > 0, got {max_dt!r}")

    n_grid = max(1, math.ceil(t_end / max_dt))
    grid = np.linspace(0.0, t_end, n_grid + 1)
    kink_normals = [s.normal for s in surfaces]
    if albedo not in ("exact", "simple"):
        raise ValueError(f"albedo model must be 'exact' or 'simple', got {albedo!r}")
    if albedo == "simple":
        kink_normals.append((0.0, 0.0, 1.0))  # zenith: cos(theta_ss) = 0
    kinks = [_incidence_zero_crossings(orbit, n, grid) for n in kink_normals]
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

    # Sun direction in the local frame, one row per table row.
    sun_local = np.einsum("kij,i->kj", local_frame(orbit, t_rows), orbit.sun_direction())
    normals = np.array([surf.normal for surf in surfaces])
    H = orbit.radius / (EARTH_RADIUS + environment.source_altitude)  # source sphere
    if not H > 1.0:
        raise ValueError("the orbit must be above the source sphere (source_altitude)")
    cos_sun = np.clip(sun_local @ normals.T, 0.0, None)
    # Not multiplied by the sunlit flag: from inside the cylindrical shadow no
    # sunlit part of the source sphere is visible, so F_a is zero there by
    # geometry (D-016, D-017).
    F_a = albedo_view_factor(sun_local, normals, H, model=albedo)
    a = np.full(t_rows.size, environment.albedo)
    if environment.sza_correction:
        theta_ss = np.degrees(np.arccos(np.clip(sun_local[:, 2], -1.0, 1.0)))
        a = a + sza_albedo_correction(theta_ss)
    # Nadir pointing: the angle between a normal and the direction to the
    # Earth's centre (0, 0, -1) is fixed, so the IR load is constant.
    F_E = earth_view_factor(np.arccos(np.clip(-normals[:, 2], -1.0, 1.0)), H)

    S = environment.solar_flux
    loads: dict[str, NDArray[np.float64]] = {}
    for j, surf in enumerate(surfaces):
        solar = surf.absorptivity * S * surf.area * cos_sun[:, j] * lit_rows
        reflected = surf.absorptivity * a * S * surf.area * F_a[:, j]
        ir = surf.emissivity * environment.earth_ir * surf.area * F_E[j]
        total = loads.get(surf.node, np.zeros(t_rows.size))
        loads[surf.node] = total + solar + reflected + ir
    return LoadTable(t_rows, loads)


def _incidence_zero_crossings(
    orbit: CircularOrbit, normal: tuple[float, float, float], grid: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Times where n . s changes sign (a kink in a load), by bisection."""
    s = orbit.sun_direction()
    n = np.asarray(normal)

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
