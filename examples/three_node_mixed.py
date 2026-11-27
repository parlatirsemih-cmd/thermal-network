"""Heater conducting to a radiator that radiates to deep space (validation case V-03).

Run:  python examples/three_node_mixed.py
"""

from thermal_network import Model, solve_steady


def build() -> Model:
    m = Model()
    m.add_node("heater", capacitance=50.0, T0=293.15, q=10.0)
    m.add_node("radiator", capacitance=50.0, T0=293.15)
    m.add_boundary("space", T=3.0)
    m.add_conductor("heater", "radiator", G=1.0)
    m.add_radiative_link("radiator", "space", R=0.01)
    return m


if __name__ == "__main__":
    model = build()
    T = solve_steady(model)
    for node, Ti in zip(model.nodes, T, strict=True):
        print(f"{node.name:>10s}: {Ti:8.3f} K  ({Ti - 273.15:7.2f} degC)")
