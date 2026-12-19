"""Monte Carlo view factors (V-17, D-025)."""

from __future__ import annotations

import numpy as np
import pytest
from models import V17_N, V17_SEED, V17_TOL, v17_cases, worst_z

from thermal_network.view_factors import (
    BOX_FACES,
    Rectangle,
    box_rectangles,
    monte_carlo_view_factors,
    parallel_rectangles,
)


@pytest.mark.parametrize("case", v17_cases(), ids=lambda c: c[0])
def test_matches_closed_forms(case: tuple[str, list[Rectangle], np.ndarray]) -> None:
    _, surfaces, F = case
    F_mc = monte_carlo_view_factors(surfaces, V17_N, seed=V17_SEED)
    assert worst_z(F_mc, F, V17_N) <= V17_TOL


def test_closed_box_loses_no_rays() -> None:
    """Every ray from a face of a closed box hits another face, also near
    edges and corners."""
    F = monte_carlo_view_factors(box_rectangles(0.1, 0.1, 0.34), 50_000, seed=1)
    assert np.allclose(F.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert np.all(np.diag(F) == 0.0)


def test_box_rectangles_face_inwards() -> None:
    faces = box_rectangles(2.0, 3.0, 5.0)
    centre = np.array([1.0, 1.5, 2.5])
    for name, face in zip(BOX_FACES, faces, strict=True):
        middle = np.add(face.origin, 0.5 * (np.add(face.u, face.v)))
        assert (centre - middle) @ face.normal > 0.0, name
    assert [f.area for f in faces] == pytest.approx([15.0, 15.0, 10.0, 10.0, 6.0, 6.0])


def test_open_scene_rays_escape() -> None:
    """Two parallel squares: what does not reach the other one goes to space."""
    bottom = Rectangle((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    top = Rectangle((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    F = monte_carlo_view_factors([bottom, top], 100_000, seed=3)
    exact = parallel_rectangles(1.0, 1.0, 1.0)
    assert F[0, 1] == pytest.approx(exact, abs=4 * np.sqrt(exact * (1 - exact) / 1e5))
    assert F.sum(axis=1).max() < 0.25


def test_shadowing_and_one_sided_surfaces() -> None:
    """A plate of the same size halfway between two parallel squares hides
    them from each other completely. Seen from the bottom it is the face of
    a square at half the gap. If the plate faces away (one-sided), it is
    transparent and the squares see each other again."""
    a, c = 1.0, 1.0
    bottom = Rectangle((0.0, 0.0, 0.0), (a, 0.0, 0.0), (0.0, a, 0.0))  # +z
    top = Rectangle((0.0, 0.0, c), (0.0, a, 0.0), (a, 0.0, 0.0))  # -z
    under = Rectangle((0.0, 0.0, c / 2), (0.0, a, 0.0), (a, 0.0, 0.0))  # -z, faces bottom
    over = Rectangle((0.0, 0.0, c / 2), (a, 0.0, 0.0), (0.0, a, 0.0))  # +z, faces top
    n = 100_000
    F = monte_carlo_view_factors([bottom, top, under, over], n, seed=5)
    assert F[0, 1] == 0.0 and F[1, 0] == 0.0
    half = parallel_rectangles(a, a, c / 2)
    assert F[0, 2] == pytest.approx(half, abs=4 * np.sqrt(half * (1 - half) / n))
    assert F[1, 3] == pytest.approx(half, abs=4 * np.sqrt(half * (1 - half) / n))

    F = monte_carlo_view_factors([bottom, top, over], n, seed=5)  # only the upper side
    full = parallel_rectangles(a, a, c)
    assert F[0, 1] == pytest.approx(full, abs=4 * np.sqrt(full * (1 - full) / n))
    assert F[0, 2] == 0.0  # seen from behind: transparent


def test_same_seed_same_result() -> None:
    faces = box_rectangles(1.0, 2.0, 3.0)
    a = monte_carlo_view_factors(faces, 20_000, seed=7, chunk=3_000)
    b = monte_carlo_view_factors(faces, 20_000, seed=7, chunk=3_000)
    c = monte_carlo_view_factors(faces, 20_000, seed=8, chunk=3_000)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="area"):
        Rectangle((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        Rectangle((0.0, 0.0, np.nan), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="n_rays"):
        monte_carlo_view_factors(box_rectangles(1.0, 1.0, 1.0), 0)


@pytest.mark.parametrize("offset", [0.0, 6.8e6])
def test_result_does_not_depend_on_the_coordinate_origin(offset: float) -> None:
    """Two 0.1 m squares 1 mm apart, moved far from the origin (an
    Earth-centred frame) and turned: still within 4 standard errors of the
    closed form. The hit threshold must follow the scene's size, not the
    size of its coordinates."""
    c, s = np.cos(0.7), np.sin(0.7)
    x, y = np.array([0.1 * c, 0.1 * s, 0.0]), np.array([-0.1 * s, 0.1 * c, 0.0])
    o = np.array([offset, -0.5 * offset, 0.25 * offset])
    pair = [
        Rectangle(tuple(o), tuple(x), tuple(y)),
        Rectangle(tuple(o + [0.0, 0.0, 0.001]), tuple(y), tuple(x)),
    ]
    n = 100_000
    F_mc = monte_carlo_view_factors(pair, n, seed=5)[0, 1]
    F = parallel_rectangles(0.1, 0.1, 0.001)
    assert abs(F_mc - F) < 4.0 * np.sqrt(F * (1.0 - F) / n)


def rotated_cube(shift: float) -> list[Rectangle]:
    rotation = np.array(
        [
            [0.6348210172520499, -0.6061175001512874, -0.4791908305314559],
            [-0.6558718609803583, -0.09486830663590712, -0.7488872454316449],
            [0.40845364244823906, 0.7896971447373919, -0.45775980772057345],
        ]
    )
    return [
        Rectangle(tuple(rotation @ r.origin + shift), tuple(rotation @ r.u), tuple(rotation @ r.v))
        for r in box_rectangles(0.1, 0.1, 0.1)
    ]


def test_rotated_closed_cube_at_earth_scale() -> None:
    # Formerly one ray from face 5 escaped through a rounded shared edge.
    local = monte_carlo_view_factors(rotated_cube(0.0), 200_000, seed=188, enforce="closed")
    far = monte_carlo_view_factors(rotated_cube(1e7), 200_000, seed=188, enforce="closed")
    np.testing.assert_allclose(far, local, rtol=0, atol=1e-12)


def test_real_slit_still_leaks_at_earth_scale() -> None:
    faces = rotated_cube(1e7)
    lid = faces[4]
    # A 0.1 mm slit along the lid is well above input roundoff.
    faces[4] = Rectangle(lid.origin, tuple(0.999 * np.array(lid.u)), lid.v)
    with pytest.raises(ValueError, match="escaped"):
        monte_carlo_view_factors(faces, 20_000, seed=188, enforce="closed")
    for mode in (None, "open"):
        F = monte_carlo_view_factors(faces, 20_000, seed=188, enforce=mode)
        assert np.any(F.sum(axis=1) < 1.0 - 1e-6)
