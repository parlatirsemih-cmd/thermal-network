"""Spacecraft attitude: body axes fixed in the local or in the inertial frame (D-019).

Two reference frames:

- "local": ram, orbit normal, zenith (D-015); rotates with the orbit. Nadir
  pointing is the identity; fixed yaw, pitch or roll offsets are other
  constant rotations.
- "inertial": the orbit frame of D-014 (x towards orbit noon, i.e. the Sun's
  projection on the orbit plane; z along the orbit normal). For a circular
  orbit and a fixed Sun, a sun-pointing spacecraft is fixed in this frame.

Convention: ``rotation`` maps body components to frame components,
``v_frame = rotation @ v_body``; its columns are the body x, y, z axes
written in the reference frame. Using the transpose by mistake swaps the
body and frame roles; tests with a 90 deg yaw catch that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from thermal_network.orbit import CircularOrbit

Frame = Literal["local", "inertial"]
ROTATION_TOL = 1e-9  # orthonormality and determinant tolerance


@dataclass(frozen=True)
class Attitude:
    """Body axes relative to the local or the inertial frame.

    Attributes:
        frame: "local" or "inertial" (see the module docstring).
        rotation: 3 x 3 rotation matrix, body -> frame components
            (``v_frame = rotation @ v_body``), stored as nested tuples.
    """

    frame: Frame
    rotation: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if self.frame not in ("local", "inertial"):
            raise ValueError(f"frame must be 'local' or 'inertial', got {self.frame!r}")
        R = np.asarray(self.rotation, dtype=np.float64)
        if R.shape != (3, 3) or not np.all(np.isfinite(R)):
            raise ValueError("rotation must be a finite 3 x 3 matrix")
        if np.abs(R.T @ R - np.eye(3)).max() > ROTATION_TOL:
            raise ValueError("rotation must have orthonormal columns")
        if abs(np.linalg.det(R) - 1.0) > ROTATION_TOL:
            raise ValueError("rotation must have determinant +1 (no reflection)")
        object.__setattr__(self, "rotation", tuple(tuple(float(x) for x in row) for row in R))

    @property
    def matrix(self) -> NDArray[np.float64]:
        """The rotation as a NumPy array (body -> frame)."""
        return np.asarray(self.rotation, dtype=np.float64)

    @classmethod
    def nadir(cls) -> Attitude:
        """Body axes = local axes (ram, orbit normal, zenith)."""
        return cls("local", _as_tuple(np.eye(3)))

    @classmethod
    def local(cls, rotation: ArrayLike) -> Attitude:
        """Body axes fixed in the local frame, ``v_local = rotation @ v_body``."""
        return cls("local", _as_tuple(rotation))

    @classmethod
    def inertial(cls, rotation: ArrayLike) -> Attitude:
        """Body axes fixed in the orbit frame, ``v_orbit = rotation @ v_body``."""
        return cls("inertial", _as_tuple(rotation))

    @classmethod
    def sun_pointing(
        cls,
        orbit: CircularOrbit,
        primary: ArrayLike = (0.0, 0.0, 1.0),
        secondary: ArrayLike = (0.0, 1.0, 0.0),
    ) -> Attitude:
        """Body ``primary`` axis to the Sun, body ``secondary`` axis as close as
        possible to the orbit normal.

        At beta = +-90 deg the Sun lies on the orbit normal and the secondary
        target is undefined. The limit from |beta| < 90 deg is used instead:
        the normal's part across the Sun direction is cos(beta) (-sin(beta), 0,
        cos(beta)), which tends to -sign(beta) times orbit noon (orbit frame x),
        so the attitude does not flip by 180 deg at beta = +-90 deg.
        """
        s = orbit.sun_direction()
        normal = np.array([0.0, 0.0, 1.0])
        second = normal - (normal @ s) * s
        if np.linalg.norm(second) < 1e-9:  # |cos(beta)| < 1e-9: limit from inside
            second = -np.sign(s[2]) * np.array([1.0, 0.0, 0.0])
        target = _triad(s, second)
        p, q = np.asarray(primary, dtype=np.float64), np.asarray(secondary, dtype=np.float64)
        body = _triad(p, q)
        return cls("inertial", _as_tuple(target @ body.T))


def _triad(first: NDArray[np.float64], second: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthonormal right-handed axes as columns: first, second made orthogonal
    to first, and their cross product."""
    e1 = first / np.linalg.norm(first)
    b = second - (second @ e1) * e1
    norm = np.linalg.norm(b)
    if not norm > 1e-9 * np.linalg.norm(second):
        raise ValueError("primary and secondary axes must not be parallel")
    e2 = b / norm
    return np.column_stack([e1, e2, np.cross(e1, e2)])


def _as_tuple(rotation: ArrayLike) -> tuple[tuple[float, float, float], ...]:
    R = np.asarray(rotation, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError("rotation must be a 3 x 3 matrix")
    return tuple((float(r[0]), float(r[1]), float(r[2])) for r in R)
