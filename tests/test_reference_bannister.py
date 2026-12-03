"""R-01b: tilted plate albedo factor against Bannister, NASA TN D-2750, Fig. 18."""

from __future__ import annotations

import numpy as np
import pytest
from models import R01B_DASHED_IR, R01B_GAMMA, R01B_SOLID, R01B_TOL, r01b_albedo_factor

from thermal_network import earth_view_factor
from thermal_network.orbit import EARTH_RADIUS


@pytest.mark.parametrize(("altitude_km", "value"), R01B_DASHED_IR)
def test_r01b_source_uncertainty_from_the_known_ir_curve(altitude_km: float, value: float) -> None:
    """The dashed F for IR has a closed form; its deviation (source
    uncertainty, mostly the figure's own plotting) stays inside the tolerance."""
    H = (EARTH_RADIUS + altitude_km * 1e3) / EARTH_RADIUS
    exact = float(earth_view_factor(np.radians(R01B_GAMMA), H)[0])
    assert abs(value - exact) <= R01B_TOL


@pytest.mark.parametrize(("theta_s", "phi_c", "altitude_km", "value"), R01B_SOLID)
def test_r01b_exact_albedo_matches_the_integrated_curves(
    theta_s: float, phi_c: float | None, altitude_km: float, value: float
) -> None:
    assert abs(r01b_albedo_factor(theta_s, phi_c, altitude_km) - value) <= R01B_TOL


def test_r01b_azimuth_order_at_theta_60_and_90() -> None:
    """Tilted towards the Sun (phi_c = 0) gets the most, away (180) the least,
    as in the figure; the simple model gives all three the same value."""
    for theta_s in (60.0, 90.0):
        for h in (1250.0, 2300.0, 3300.0):
            values = [r01b_albedo_factor(theta_s, p, h) for p in (0.0, 90.0, 180.0)]
            assert values[0] > values[1] > values[2]
