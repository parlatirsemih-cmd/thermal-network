"""V-24. Independent scalar balance and derivatives for the note 06 example."""

import math

from scipy.constants import Stefan_Boltzmann
from scipy.optimize import brentq


def reference():
    # Keep the reference inputs independent of the model builder.
    area, outer, eps, wall = 0.02, 0.08, 0.8, 0.6
    q, g, bath = 4.0, 0.1, 280.0
    exchange = 1 / (1 / (eps * area) + (1 / wall - 1) / outer)
    k = Stefan_Boltzmann * exchange

    def imbalance(t):
        return g * (t - bath) + k * (t**4 - bath**4) - q

    t = brentq(imbalance, bath, bath + q / g)
    slope = g + 4 * k * t**3
    d_area = exchange**2 / (area * eps**2)
    d_eps = -Stefan_Boltzmann * d_area * (t**4 - bath**4) / slope
    effects = {
        "Q": 0.20 / (slope * math.sqrt(3)),
        "G": -(t - bath) * 0.01 / (slope * math.sqrt(3)),
        "eps": d_eps * 0.04 / math.sqrt(3),
    }
    return t, exchange, effects, math.hypot(*effects.values())
