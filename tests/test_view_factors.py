"""View factors between rectangles (V-15, D-023)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from models import V15_BOXES, V15_PARALLEL, V15_PERPENDICULAR, V15_TOL, box_areas
from view_factor_reference import parallel_reference, perpendicular_reference

from thermal_network.view_factors import (
    BOX_FACES,
    box_view_factors,
    parallel_rectangles,
    perpendicular_rectangles,
)


@pytest.mark.parametrize("dims", V15_PARALLEL)
def test_parallel_matches_contour_integration(dims: tuple[float, float, float]) -> None:
    assert abs(parallel_rectangles(*dims) - parallel_reference(*dims)) <= V15_TOL


@pytest.mark.parametrize("dims", V15_PERPENDICULAR)
def test_perpendicular_matches_contour_integration(dims: tuple[float, float, float]) -> None:
    assert abs(perpendicular_rectangles(*dims) - perpendicular_reference(*dims)) <= V15_TOL


@pytest.mark.parametrize("dims", V15_BOXES)
def test_box_rows_sum_to_one_and_reciprocity(dims: tuple[float, float, float]) -> None:
    F = box_view_factors(*dims)
    A = box_areas(*dims)
    assert np.allclose(F.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    AF = A[:, None] * F
    assert np.allclose(AF, AF.T, rtol=1e-13, atol=0.0)
    assert np.all(np.diag(F) == 0.0)
    assert np.all(F >= 0.0)


def test_cube_faces_share_almost_equally() -> None:
    """Opposite and adjacent faces of a cube get nearly 1/5 each; 1 + 4 = 5 faces."""
    F = box_view_factors(1.0, 1.0, 1.0)
    opposite, adjacent = F[0, 1], F[0, 2]
    assert opposite == pytest.approx(0.2, abs=2e-4)
    assert adjacent == pytest.approx(0.2, abs=1e-4)
    assert opposite < adjacent  # touching faces see each other slightly more


def test_box_face_order() -> None:
    """+x sees -x through the x gap: F depends on lx only through the gap."""
    F = box_view_factors(2.0, 0.3, 0.5)
    assert BOX_FACES[:2] == ("+x", "-x")
    assert F[0, 1] == pytest.approx(parallel_rectangles(0.3, 0.5, 2.0))
    assert F[0, 2] == pytest.approx(perpendicular_rectangles(0.5, 0.3, 2.0))  # +x -> +y


def test_symmetry_and_limits() -> None:
    assert parallel_rectangles(0.2, 3.0, 0.7) == pytest.approx(parallel_rectangles(3.0, 0.2, 0.7))
    assert parallel_rectangles(1e3, 1e3, 1.0) > 0.99  # large plates close together
    # Reciprocity between the two orientations: A_1 F_12 = A_2 F_21.
    a1, a2 = 1.0 * 0.2, 1.0 * 3.0
    f12, f21 = perpendicular_rectangles(1.0, 0.2, 3.0), perpendicular_rectangles(1.0, 3.0, 0.2)
    assert a1 * f12 == pytest.approx(a2 * f21, rel=1e-14)


@pytest.mark.parametrize("c", [1e2, 1e3, 1e4])
def test_parallel_far_apart(c: float) -> None:
    """F -> A / (pi c^2) for distant plates. The textbook form, with log() of
    a ratio close to 1, lost the result here (0 at c = 1e4, 1e-4 off at 1e3);
    log1p keeps it (D-023)."""
    far = 1.0 / (math.pi * c * c)
    assert parallel_rectangles(1.0, 1.0, c) == pytest.approx(far, rel=1e-6 + 1.0 / c**2)
    # A tall wall next to a narrow strip takes almost half its view.
    assert perpendicular_rectangles(1e3, 1e-3, 1e3) == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_rejects_bad_lengths(bad: float) -> None:
    with pytest.raises(ValueError):
        parallel_rectangles(1.0, bad, 1.0)
    with pytest.raises(ValueError):
        perpendicular_rectangles(bad, 1.0, 1.0)
    with pytest.raises(ValueError):
        box_view_factors(1.0, 1.0, bad)
