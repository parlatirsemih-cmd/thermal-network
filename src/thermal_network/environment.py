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

from thermal_network._checks import check_area, warn
from thermal_network.attitude import Attitude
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
        normal: Outward normal in body axes, normalised on creation. With the
            default nadir attitude the body axes are the local axes (ram,
            orbit normal, zenith); see ``Attitude`` (D-019).
    """

    node: str
    area: float
    absorptivity: float
    emissivity: float
    normal: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.area) and self.area > 0.0):
            raise ValueError(f"area of {self.node!r} must be finite and > 0, got {self.area!r}")
        check_area(f"area of {self.node!r}", self.area, 3)
        for name in ("absorptivity", "emissivity"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"{name} of {self.node!r} must be in [0, 1], got {value!r}")
        n = np.asarray(self.normal, dtype=np.float64)
        length = float(np.linalg.norm(n))
        if n.shape != (3,) or not np.all(np.isfinite(n)) or length == 0.0:
            raise ValueError(f"normal of {self.node!r} must be a non-zero 3-vector")
        object.__setattr__(self, "normal", tuple(float(c) for c in n / length))

    def add_to(self, model: Model, space: str = "space") -> RadiativeLink | None:
        """Add this surface's emission to deep space: R = eps * A to ``space``.

        With eps = 0 the surface emits nothing and no link is added (None is
        returned); its absorbed sunlight still comes through ``orbital_loads``.
        Warns if an equal surface was added before, since it then emits twice.
        """
        if self in model._surfaces:
            warn(
                f"an equal surface of {self.node!r} was added before, so it now emits twice. "
                "If these are two surfaces, add their areas in one",
                2,
            )
        model._surfaces.append(self)
        if self.emissivity == 0.0:
            model.index(self.node)  # same name checks as with a link
            model.index(space)
            return None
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
    if not (math.isfinite(H) and H > 1.0):
        raise ValueError(f"H must be > 1 and finite, got {H!r}")
    g = np.atleast_1d(np.asarray(gamma, dtype=np.float64))
    if not np.all(np.isfinite(g) & (g >= 0.0) & (g <= math.pi)):
        raise ValueError("gamma must be a finite angle in [0, pi] radians")
    phi = math.asin(1.0 / H)
    x = math.sqrt(H * H - 1.0)
    full = g <= math.pi / 2 - phi  # the whole visible cap is in front of the surface
    none = g >= math.pi / 2 + phi
    out = np.where(full, np.cos(g) / H**2, 0.0)
    part = ~full & ~none
    if part.any():
        gp = g[part]
        # At grazing incidence the branch comparison and tan can disagree
        # by a few ulps. Keep both inverse functions in their physical domain.
        y = np.clip(-x / np.tan(gp), -1.0, 1.0)
        s = np.sqrt(1.0 - y * y)
        out[part] = (np.cos(gp) * np.arccos(y) - x * np.sin(gp) * s) / (math.pi * H**2) + np.arctan(
            np.sin(gp) * s / x
        ) / math.pi
    return np.asarray(np.clip(out, 0.0, 1.0 / H**2), dtype=np.float64)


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
        sun_local: Unit Sun direction(s) in the local frame, shape (3,) or (n, 3).
        normals: Unit surface normal(s) in the local frame, shape (3,) or (k, 3),
            or one set per Sun direction, shape (n, k, 3) (attitudes not
            fixed in the local frame, D-019).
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
    if not (math.isfinite(H) and H > 1.0):
        raise ValueError(f"H must be > 1 and finite, got {H!r}")
    s = np.atleast_2d(np.asarray(sun_local, dtype=np.float64))
    n = np.asarray(normals, dtype=np.float64)
    n = n.reshape(1, 3) if n.ndim == 1 else n
    per_row = n.ndim == 3
    if s.ndim != 2 or n.ndim not in (2, 3) or s.shape[1] != 3 or n.shape[-1] != 3:
        raise ValueError("sun_local and normals must have 3 components")
    for label, vectors in (("sun_local", s), ("normals", n)):
        if not np.all(np.isfinite(vectors)) or not np.allclose(
            np.linalg.norm(vectors, axis=-1), 1.0, atol=1e-6, rtol=0.0
        ):
            raise ValueError(f"{label} must contain finite unit vectors")
    if per_row and n.shape[0] != s.shape[0]:
        raise ValueError("per-row normals need one set per Sun direction")
    if model == "simple":
        gamma = np.arccos(np.clip(-n[..., 2], -1.0, 1.0))
        F_E = earth_view_factor(gamma.ravel(), H).reshape(gamma.shape)
        return np.clip(s[:, 2:3], 0.0, None) * (F_E if per_row else F_E[None, :])
    if model != "exact":
        raise ValueError(f"albedo model must be 'exact' or 'simple', got {model!r}")
    P, d_hat, weight = _cap_points(H)
    k = n.shape[-2]
    out = np.empty((s.shape[0], k))
    if not per_row:
        # Normals fixed in the local frame: fold cos(th_s) into the weights once.
        geometry = np.clip(d_hat @ n.T, 0.0, None) * weight[:, None]
        seen = geometry.any(axis=1)  # points no surface sees are dropped
        P, geometry = P[seen], geometry[seen]
    for start in range(0, s.shape[0], ALBEDO_CHUNK):  # bounded memory for long tables
        rows = slice(start, start + ALBEDO_CHUNK)
        sunlit = np.clip(s[rows] @ P.T, 0.0, None)
        if not per_row:
            out[rows] = sunlit @ geometry
            continue
        sunlit = sunlit * weight
        for j in range(k):
            cos_s = np.clip(n[rows, j, :] @ d_hat.T, 0.0, None)
            out[rows, j] = np.sum(sunlit * cos_s, axis=1)
    return out


def _cap_points(
    H: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Points P on the visible cap (unit sphere, satellite at (0, 0, H)), the
    unit vectors from the satellite to them, and the weights
    (1/pi) cos(th_e) / d^2 dA. The surface factor cos(th_s) = max(0, n . d_hat)
    is applied by the caller. Gauss-Legendre in the polar angle from the
    sub-satellite point, midpoint rule in the azimuth."""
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
    return P, d / dist[:, None], dA * cos_e / (math.pi * dist**2)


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
    attitude: Attitude | None = None,
) -> LoadTable:
    """Direct solar, albedo and Earth IR loads on the surfaces, as a ``LoadTable``.

    Sampled at most ``max_dt`` apart (the piecewise-linear error of a cosine is
    about (omega max_dt)^2 / 8, 1.4e-4 at 30 s for a 90 min orbit), plus the
    exact eclipse entries and exits (jumps) and the times where a surface's
    solar incidence crosses zero (kinks). With ``albedo="simple"`` also the
    times where theta_ss crosses 90 deg (the simple albedo has a kink there;
    the exact one goes smoothly to zero). Loads of surfaces on the same node add.
    Surface normals are in body axes; ``attitude`` (default: nadir pointing)
    places the body axes in the local or the inertial frame (D-019).
    """
    if not surfaces:
        raise ValueError("need at least one surface")
    if not (math.isfinite(t_end) and t_end > 0.0):
        raise ValueError(f"t_end must be finite and > 0, got {t_end!r}")
    if not (math.isfinite(max_dt) and max_dt > 0.0):
        raise ValueError(f"max_dt must be finite and > 0, got {max_dt!r}")

    if albedo not in ("exact", "simple"):
        raise ValueError(f"albedo model must be 'exact' or 'simple', got {albedo!r}")
    attitude = Attitude.nadir() if attitude is None else attitude
    body_normals = np.array([surf.normal for surf in surfaces])

    n_grid = max(1, math.ceil(t_end / max_dt))
    grid = np.linspace(0.0, t_end, n_grid + 1)
    kinks = [_incidence_zero_crossings(orbit, attitude, body_normals, grid)]
    if albedo == "simple":  # zenith: cos(theta_ss) = 0
        zenith = np.array([[0.0, 0.0, 1.0]])
        kinks.append(_incidence_zero_crossings(orbit, Attitude.nadir(), zenith, grid))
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

    # Sun direction and normals in the local frame, one row per table row.
    sun_local = np.einsum("kij,i->kj", local_frame(orbit, t_rows), orbit.sun_direction())
    normals = _local_normals(orbit, attitude, body_normals, t_rows)  # (k, 3) or (rows, k, 3)
    H = orbit.radius / (EARTH_RADIUS + environment.source_altitude)  # source sphere
    if not (math.isfinite(H) and H > 1.0):
        raise ValueError("the orbit must be above the source sphere (source_altitude)")
    if normals.ndim == 2:
        cos_sun = np.clip(sun_local @ normals.T, 0.0, None)
    else:
        cos_sun = np.clip(np.einsum("rkj,rj->rk", normals, sun_local), 0.0, None)
    # Not multiplied by the sunlit flag: from inside the cylindrical shadow no
    # sunlit part of the source sphere is visible, so F_a is zero there by
    # geometry (D-016, D-017).
    F_a = albedo_view_factor(sun_local, normals, H, model=albedo)
    a = np.full(t_rows.size, environment.albedo)
    if environment.sza_correction:
        theta_ss = np.degrees(np.arccos(np.clip(sun_local[:, 2], -1.0, 1.0)))
        a = a + sza_albedo_correction(theta_ss)
    # The angle between a normal and the direction to the Earth's centre
    # (0, 0, -1) is fixed for attitudes fixed in the local frame (constant IR)
    # and changes with time for inertial ones.
    gamma = np.arccos(np.clip(-normals[..., 2], -1.0, 1.0))
    F_E = np.broadcast_to(earth_view_factor(gamma.ravel(), H).reshape(gamma.shape), cos_sun.shape)

    S = environment.solar_flux
    loads: dict[str, NDArray[np.float64]] = {}
    for j, surf in enumerate(surfaces):
        solar = surf.absorptivity * S * surf.area * cos_sun[:, j] * lit_rows
        reflected = surf.absorptivity * a * S * surf.area * F_a[:, j]
        ir = surf.emissivity * environment.earth_ir * surf.area * F_E[:, j]
        total = loads.get(surf.node, np.zeros(t_rows.size))
        loads[surf.node] = total + solar + reflected + ir
    table = LoadTable(t_rows, loads)
    table._emitting = frozenset(surf.node for surf in surfaces if surf.emissivity > 0.0)
    return table


def _local_normals(
    orbit: CircularOrbit,
    attitude: Attitude,
    body_normals: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Normals in the local frame: shape (k, 3) for attitudes fixed in the
    local frame, (len(t), k, 3) for inertial ones."""
    in_frame = body_normals @ attitude.matrix.T  # v_frame = R @ v_body, row-wise
    if attitude.frame == "local":
        return np.asarray(in_frame, dtype=np.float64)
    # Local components are the projections on the local axes: L^T @ v_orbit.
    return np.asarray(np.einsum("rij,ki->rkj", local_frame(orbit, t), in_frame), dtype=np.float64)


def _incidence_zero_crossings(
    orbit: CircularOrbit,
    attitude: Attitude,
    body_normals: NDArray[np.float64],
    grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Times where n . s changes sign for any of the normals (a kink in a
    load), plus extra samples for short intervals of positive incidence.

    For a normal fixed in the local frame, n . s = A cos(w t) + B sin(w t) + C
    exactly (w = 2 pi / P; the frame turns uniformly about the orbit normal,
    the Sun is fixed). A, B, C follow from three values, and the roots from
    w t = phi +- arccos(-C / R), R = hypot(A, B), phi = atan2(B, A).
    A short positive lobe can straddle a grid point or an orbit boundary.
    Sample the whole lobe before clipping to the requested time window.
    None for inertial attitudes: n . s is constant.
    """
    if attitude.frame == "inertial":
        return np.empty(0)
    s = orbit.sun_direction()
    in_local = body_normals @ attitude.matrix.T
    P = orbit.period
    w = 2.0 * math.pi / P
    t0, t1 = float(grid[0]), float(grid[-1])
    found: list[NDArray[np.float64]] = []
    for n in in_local:
        f = local_frame(orbit, np.array([0.0, P / 4.0, P / 2.0])) @ n @ s
        C = 0.5 * (f[0] + f[2])
        A, B = f[0] - C, f[1] - C
        R = math.hypot(A, B)
        if R == 0.0 or abs(C) >= R:
            continue  # never changes sign (or only touches zero)
        phi, half = math.atan2(B, A), math.acos(-C / R)
        # Incidence is positive from phi - half to phi + half, modulo 2 pi.
        # For a grazing (nearly parabolic) lobe the relative trapezoid
        # error with m equal intervals is about 1/m^2. Use at least 32.
        start, end = (phi - half) / w, (phi + half) / w
        count = 32 if end - start < 32 * (grid[1] - grid[0]) else 1
        base = np.linspace(start, end, count + 1)
        k = np.arange(math.floor((t0 - end) / P), math.ceil((t1 - start) / P) + 1)
        samples = (base[None, :] + P * k[:, None]).ravel()
        found.append(samples[(samples > t0) & (samples < t1)])
    if not found:
        return np.empty(0)
    return np.asarray(np.concatenate(found), dtype=np.float64)
