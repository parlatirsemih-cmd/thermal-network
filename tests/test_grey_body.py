"""Tests for the grey-body exchange factor (V-14, D-020)."""

from __future__ import annotations

import pytest
from models import V14_TOL, expected_v14, make_v14_model

from thermal_network import grey_body_R, solve_steady


def test_v14_concentric_spheres_match_the_closed_form() -> None:
    m = make_v14_model()
    T = solve_steady(m)
    assert abs(T[m.index("inner")] - expected_v14()) <= V14_TOL


def test_parallel_plates() -> None:
    """Large parallel plates: R = A / (1/eps_a + 1/eps_b - 1)."""
    assert grey_body_R(0.8, 2.0, 0.8, 2.0, 1.0) == pytest.approx(2.0 / 1.5, rel=1e-15)
    # eps * A * F would be 1.6: 20 % too much
    assert 0.8 * 2.0 / grey_body_R(0.8, 2.0, 0.8, 2.0, 1.0) == pytest.approx(1.2, rel=1e-15)


def test_black_surfaces_give_area_times_view_factor() -> None:
    assert grey_body_R(1.0, 0.5, 1.0, 3.0, 0.4) == pytest.approx(0.5 * 0.4, rel=1e-15)


def test_symmetric_under_reciprocity() -> None:
    """A_a F_ab = A_b F_ba gives the same R from either side."""
    A_a, A_b, F_ab = 0.3, 0.9, 0.6
    F_ba = A_a * F_ab / A_b
    assert grey_body_R(0.7, A_a, 0.4, A_b, F_ab) == pytest.approx(
        grey_body_R(0.4, A_b, 0.7, A_a, F_ba), rel=1e-14
    )


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0.0, 1.0, 0.5, 1.0, 0.5), "emissivity_a"),
        ((0.5, 1.0, 1.2, 1.0, 0.5), "emissivity_b"),
        ((0.5, -1.0, 0.5, 1.0, 0.5), "area_a"),
        ((0.5, 1.0, 0.5, 1.0, 1.5), "F_ab"),
    ],
)
def test_bad_input(args: tuple[float, float, float, float, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        grey_body_R(*args)


def test_impossible_view_factor_pair_is_rejected() -> None:
    """A_a F_ab = A_b F_ba with F_ba <= 1: A_a = 1, A_b = 0.1 and F_ab = 0.5
    would need F_ba = 5."""
    with pytest.raises(ValueError, match="F_ba"):
        grey_body_R(1.0, 1.0, 1.0, 0.1, 0.5)
    assert grey_body_R(1.0, 1.0, 1.0, 0.1, 0.1) > 0.0  # F_ba = 1 is allowed
