"""Hemispherical emissivity from a normal one (V-32, V-32b, D-052)."""

from __future__ import annotations

import math

import pytest
from models import V32_NORMALS, V32B_CALORIMETRIC, V32B_NORMAL, v32_exact

from thermal_network import hemispherical_emissivity


@pytest.mark.parametrize("normal", V32_NORMALS)
def test_non_metal_matches_the_closed_form(normal: float) -> None:
    assert hemispherical_emissivity(normal) == pytest.approx(v32_exact(normal), abs=1e-12)


def test_measured_silver_teflon() -> None:
    """Calorimetry against the converted reflectometer value, within the accuracy of the latter."""
    assert hemispherical_emissivity(V32B_NORMAL) == pytest.approx(V32B_CALORIMETRIC, abs=0.010)


@pytest.mark.parametrize(
    ("normal", "metal", "ratio"),
    [
        # digitized from figures 1.1-5 and 1.1-6 of NASA/TP-2005-212792
        (0.5, False, 1.0285),
        (0.6, False, 1.0001),
        (0.7, False, 0.9759),
        (0.8, False, 0.9560),
        (0.92, False, 0.9431),
        (0.1, True, 1.2064),
        (0.2, True, 1.1375),
        (0.3, True, 1.0834),
        (0.39, True, 1.0416),
        # factor of Jakob that Heaney applies to evaporated Inconel (table 2 there)
        (0.030, True, 1.28),
    ],
)
def test_published_ratios(normal: float, metal: bool, ratio: float) -> None:
    computed = hemispherical_emissivity(normal, metal=metal) / normal
    assert computed == pytest.approx(ratio, abs=0.0021 if metal else 0.001)


def test_limits() -> None:
    assert hemispherical_emissivity(1.0) == pytest.approx(1.0, abs=1e-14)
    # a perfect conductor in the limit: Lambert's law fails by a factor 4/3
    assert hemispherical_emissivity(1e-3, metal=True) / 1e-3 == pytest.approx(4 / 3, abs=0.005)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.01, math.nan, math.inf])
def test_rejects_values_outside_the_range(bad: float) -> None:
    for metal in (False, True):
        with pytest.raises(ValueError, match="must be in"):
            hemispherical_emissivity(bad, metal=metal)


def test_asks_for_the_other_curve() -> None:
    with pytest.raises(ValueError, match="metal=True"):
        hemispherical_emissivity(0.03)
    with pytest.raises(ValueError, match="drop metal=True"):
        hemispherical_emissivity(0.82, metal=True)
