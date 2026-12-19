"""Non-negative, reciprocal Monte Carlo view factors (V-19, D-028)."""

from __future__ import annotations

import numpy as np
import pytest
from models import V17_N, V17_SEED, V19_TOL, v19_cases, v19_errors

from thermal_network import (
    Model,
    Rectangle,
    add_enclosure,
    box_rectangles,
    box_view_factors,
    monte_carlo_view_factors,
    radiosity_R,
    solve_steady,
)
from thermal_network._enforcement import enforce


@pytest.mark.parametrize("name,faces,exact,mode", v19_cases(), ids=[c[0] for c in v19_cases()])
def test_v19_against_analytic_views(
    name: str, faces: list[Rectangle], exact: np.ndarray, mode: str
) -> None:
    areas = np.array([s.area for s in faces])
    F = monte_carlo_view_factors(faces, V17_N, seed=V17_SEED, enforce=mode)
    assert np.abs(v19_errors(F, exact)).max() <= V19_TOL, name
    assert np.all(F >= 0.0) and np.all(np.diag(F) == 0.0)
    X = areas[:, None] * F
    np.testing.assert_allclose(X, X.T, rtol=1e-13, atol=0.0)
    _, to_space = radiosity_R(areas, [0.8] * len(areas), F)
    if mode == "closed":
        np.testing.assert_allclose(F.sum(axis=1), 1.0, atol=1e-11, rtol=0.0)
        assert not to_space.any()
    else:
        assert np.all(F.sum(axis=1) < 1.0) and np.all(to_space > 0)


def test_open_pair_has_known_least_squares_solution() -> None:
    # Each pair contributes two terms. Each escape contributes one.
    # After substituting the two balances, the optimum exchange area
    # is the average of 1 * 0.2 and 2 * 0.15, or 0.25 m^2.
    F = enforce(np.array([1.0, 2.0]), np.array([[0, 0.2], [0.15, 0]]), np.array([0.8, 0.85]))
    np.testing.assert_allclose(F, [[0, 0.25], [0.125, 0]], atol=1e-14, rtol=0)


def test_an_unobserved_reverse_hit_is_allowed() -> None:
    F = enforce(np.ones(2), np.array([[0, 0.02], [0.0, 0]]), np.array([0.98, 1.0]))
    np.testing.assert_allclose(F, [[0, 0.01], [0.01, 0]], atol=1e-14, rtol=0)


def test_nonnegative_bound_on_escape() -> None:
    # Unconstrained optimum (0.9 + 2.4)/2 = 1.65 would exceed the smaller
    # surface. The constrained solution is at its upper bound of 1 m^2.
    F = enforce(np.array([1.0, 3.0]), np.array([[0, 0.9], [0.8, 0]]), np.array([0.1, 0.2]))
    np.testing.assert_allclose(F, [[0, 1], [1 / 3, 0]], atol=1e-12, rtol=0)


def test_negative_pair_is_refitted_with_both_balances() -> None:
    # With F12 = 0 active and F02 = 1 - F01, the objective derivative
    # with respect to F01 is 12 F01 - 7.96.
    raw = np.array([[0.0, 0.99, 0.01], [0.01, 0.0, 0.01], [0.01, 0.01, 0.0]])
    F = enforce(np.ones(3), raw, np.array([0.0, 0.98, 0.98]))
    x = 199 / 300
    assert np.all(F >= 0.0)
    np.testing.assert_allclose(F, [[0, x, 1 - x], [x, 0, 0], [1 - x, 0, 0]], atol=1e-12, rtol=0)


def test_redundant_balances_and_infeasible_support() -> None:
    raw = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(enforce(np.ones(2), raw, np.zeros(2)), raw, atol=1e-14)
    with pytest.raises(ValueError, match="cannot balance"):
        enforce(np.array([1.0, 2.0]), raw, np.zeros(2))
    # Three fully connected surfaces, one larger than the other two combined.
    with pytest.raises(ValueError, match="cannot balance"):
        enforce(np.array([3.0, 1.0, 1.0]), 0.5 * (1 - np.eye(3)), np.zeros(3))


def test_feasible_box_is_a_fixed_point_across_scales() -> None:
    faces = box_rectangles(1.0, 1.0, 3.4)
    A = np.array([f.area for f in faces])
    exact = box_view_factors(1.0, 1.0, 3.4)
    for scale in (1e-8, 1.0, 1e8):
        F = enforce(scale * A, exact, np.zeros(6))
        np.testing.assert_allclose(F, exact, rtol=0, atol=1e-14)


def test_screen_requires_two_sides_before_enforcement() -> None:
    x, y = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    bottom = Rectangle((0.0, 0.0, 0.0), x, y)
    top = Rectangle((0.0, 0.0, 1.0), y, x)
    above = Rectangle((0.0, 0.0, 0.5), x, y)
    below = Rectangle((0.0, 0.0, 0.5), y, x)
    scene = [bottom, top, above]
    raw = monte_carlo_view_factors(scene, 2000, seed=5)
    assert raw[0, 1] > 0.0 and raw[1, 0] == 0.0
    with pytest.raises(ValueError, match="non-reciprocal visibility"):
        monte_carlo_view_factors(scene, 2000, seed=5, enforce="open")
    # Order of the two coincident sides must not matter.
    for sides in ([above, below], [below, above]):
        F = monte_carlo_view_factors([bottom, top, *sides], 2000, seed=5, enforce="open")
        assert F[0, 1] == F[1, 0] == 0.0
        assert np.count_nonzero(F) == 4


def test_single_plate_and_opening_in_a_declared_closed_box() -> None:
    faces = box_rectangles(1.0, 1.0, 1.0)
    np.testing.assert_array_equal(monte_carlo_view_factors(faces[:1], 500, enforce="open"), [[0]])
    with pytest.raises(ValueError, match="escaped"):
        monte_carlo_view_factors(faces[:-1], 2000, enforce="closed")
    with pytest.raises(ValueError, match="enforce"):
        monte_carlo_view_factors(faces, 20, enforce="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        monte_carlo_view_factors([], 20)


def test_closed_box_feeds_thermal_network_without_a_space_link() -> None:
    faces = box_rectangles(0.1, 0.1, 0.34)
    areas = [f.area for f in faces]
    names = [str(i) for i in range(6)]
    model = Model()
    model.add_boundary(names[0], 300.0)
    for name in names[1:]:
        model.add_node(name, 100.0, 280.0)
    raw = monte_carlo_view_factors(faces, 5000, seed=12)
    with pytest.raises(ValueError, match="reciprocal"):
        radiosity_R(areas, [0.8] * 6, raw)
    F = monte_carlo_view_factors(faces, 5000, seed=12, enforce="closed")
    assert len(add_enclosure(model, names, areas, [0.8] * 6, F)) == 15
    np.testing.assert_allclose(solve_steady(model), 300.0, rtol=0.0, atol=1e-8)


def test_invalid_ray_counts_fail_before_tracing() -> None:
    faces = box_rectangles(1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="n_rays"):
        monte_carlo_view_factors(faces, True, enforce="open")
    with pytest.raises(ValueError, match="chunk"):
        monte_carlo_view_factors(faces, 10, chunk=1.5, enforce="open")  # type: ignore[arg-type]


def test_open_box_end_to_end_black_surfaces() -> None:
    # Each black surface sees its neighbours and space. At a uniform
    # temperature only the aperture carries net power. Reciprocity with
    # the missing face makes its total effective area equal to the hole.
    faces = box_rectangles(0.1, 0.1, 0.34)[:-1]
    A = np.array([s.area for s in faces])
    F = monte_carlo_view_factors(faces, 50_000, seed=2026, enforce="open")
    R, to_space = radiosity_R(A, np.ones(5), F)
    np.testing.assert_allclose(R, A[:, None] * F, rtol=1e-12)
    np.testing.assert_allclose(to_space, A * (1 - F.sum(axis=1)), atol=1e-14)
    assert to_space.sum() == pytest.approx(0.01, abs=5e-4)
