"""Test networks, defined once and shared by the tests and scripts/update_validation.py.

The steady validation cases V-01..V-03 (VALIDATION.md) each have a model
builder and an ``expected_*`` function next to it, so that the parameters of a
case live in exactly one place. Closed-form formulas are in
``analytic_solutions.py``. The remaining networks are for unit tests.
"""

from __future__ import annotations

import numpy as np
from analytic_solutions import radiative_equilibrium
from numpy.typing import NDArray

from thermal_network import Model

T_SPACE = 3.0  # K, deep-space sink used by the radiative cases

# --- V-01: linear chain -----------------------------------------------------

V01_Q, V01_G12, V01_G23, V01_T_B = 10.0, 0.5, 2.0, 293.15


def make_v01_model() -> Model:
    """V-01. n1 (load q) -G12- n2 -G23- boundary n3."""
    m = Model()
    m.add_node("n1", capacitance=1.0, T0=300.0, q=V01_Q)
    m.add_node("n2", capacitance=1.0, T0=300.0)
    m.add_boundary("n3", T=V01_T_B)
    m.add_conductor("n1", "n2", V01_G12)
    m.add_conductor("n2", "n3", V01_G23)
    return m


def expected_v01() -> NDArray[np.float64]:
    """Series resistances: the full load q passes through both conductors."""
    T2 = V01_T_B + V01_Q / V01_G23
    return np.array([T2 + V01_Q / V01_G12, T2, V01_T_B])


# --- V-02: radiative equilibrium --------------------------------------------

V02_Q, V02_R = 10.0, 0.01


def make_v02_model() -> Model:
    """V-02. One node with load q radiating to deep space."""
    m = Model()
    m.add_node("n", capacitance=1.0, T0=300.0, q=V02_Q)
    m.add_boundary("space", T=T_SPACE)
    m.add_radiative_link("n", "space", V02_R)
    return m


def expected_v02() -> NDArray[np.float64]:
    return np.array([radiative_equilibrium(V02_Q, V02_R, T_SPACE), T_SPACE])


# --- V-03: conduction and radiation in series --------------------------------

V03_Q, V03_G, V03_R = 10.0, 1.0, 0.01


def make_mixed_model(T0: float = 300.0, capacitance: float = 1.0) -> Model:
    """V-03 (and V-07). heater (load q) -G- radiator -R- space.

    ``capacitance`` [J/K] of both diffusion nodes only matters for transients.
    """
    m = Model()
    m.add_node("heater", capacitance=capacitance, T0=T0, q=V03_Q)
    m.add_node("radiator", capacitance=capacitance, T0=T0)
    m.add_boundary("space", T=T_SPACE)
    m.add_conductor("heater", "radiator", G=V03_G)
    m.add_radiative_link("radiator", "space", R=V03_R)
    return m


def expected_mixed() -> NDArray[np.float64]:
    """The full load q passes through both links in series."""
    T_rad = radiative_equilibrium(V03_Q, V03_R, T_SPACE)
    return np.array([T_rad + V03_Q / V03_G, T_rad, T_SPACE])


# --- unit-test networks -----------------------------------------------------


def make_complex_model() -> Model:
    """V-03 plus a box and a second boundary: two boundaries, a negative load,
    a parallel conductor, and radiation between two diffusion nodes.

    Unlinked pairs (used by the structure test): heater-base, radiator-base,
    space-base, box-space.
    """
    m = make_mixed_model()
    m.add_node("box", capacitance=1.0, T0=300.0, q=-2.5)
    m.add_boundary("base", T=280.0)
    m.add_conductor("box", "heater", G=0.3)
    m.add_conductor("box", "base", G=2.0)
    m.add_radiative_link("box", "radiator", R=0.02)
    m.add_radiative_link("heater", "space", R=0.005)
    m.add_conductor("heater", "radiator", G=0.7)  # parallel link, adds up
    return m
