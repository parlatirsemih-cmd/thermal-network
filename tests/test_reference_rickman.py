"""R-01a: Rickman's unit box, nadir pointing, against TSS Monte Carlo."""

from __future__ import annotations

import pytest
from models import (
    R01A_CLOSED_FORM_TOL,
    R01A_TABLE,
    R01A_TOL_PERCENT,
    r01a_box_heating,
)


@pytest.mark.parametrize(("beta", "row"), R01A_TABLE.items())
def test_r01a_exact_albedo_matches_tss(beta: float, row: tuple[float, float]) -> None:
    _, tss = row
    assert abs(r01a_box_heating(beta) - tss) / tss * 100.0 <= R01A_TOL_PERCENT


@pytest.mark.parametrize(("beta", "row"), R01A_TABLE.items())
def test_r01a_simple_albedo_matches_rickman_closed_form(
    beta: float, row: tuple[float, float]
) -> None:
    """The closed form uses the same cos(theta) albedo model, view factors and
    cylindrical shadow as our simple model."""
    closed, _ = row
    assert abs(r01a_box_heating(beta, albedo="simple") - closed) <= R01A_CLOSED_FORM_TOL


def test_r01a_negative_beta_gives_the_same_total() -> None:
    assert r01a_box_heating(-70.0) == pytest.approx(r01a_box_heating(70.0), rel=1e-12)
