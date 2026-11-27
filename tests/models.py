"""Small test networks shared by the unit tests of net_heat and jacobian."""

from __future__ import annotations

from thermal_network import Model

T_SPACE = 3.0  # K


def make_mixed_model() -> Model:
    """Same network as V-03: heater -G- radiator -R- space."""
    m = Model()
    m.add_node("heater", capacitance=1.0, T0=300.0, q=10.0)
    m.add_node("radiator", capacitance=1.0, T0=300.0)
    m.add_boundary("space", T=T_SPACE)
    m.add_conductor("heater", "radiator", G=1.0)
    m.add_radiative_link("radiator", "space", R=0.01)
    return m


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
