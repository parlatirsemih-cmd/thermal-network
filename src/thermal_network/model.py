"""Thermal network model definition.

A model is a set of lumped nodes connected by linear conductors and radiative
links. All quantities are SI; temperatures are in kelvin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from thermal_network._checks import check_area, check_kelvin


@dataclass(frozen=True)
class Node:
    """A lumped (isothermal) node.

    Attributes:
        name: Unique identifier.
        capacitance: Heat capacity C = m * c_p [J/K]; ``inf`` for boundary nodes.
        T0: Initial temperature [K]; the fixed temperature for boundary nodes.
        q: Constant internal heat load [W]. Always 0 for boundary nodes.
        boundary: True if the temperature is prescribed (infinite capacitance).
    """

    name: str
    capacitance: float
    T0: float
    q: float = 0.0
    boundary: bool = False


@dataclass(frozen=True)
class Conductor:
    """Linear conductive link: Q_a->b = G * (T_a - T_b).

    Attributes:
        a: Name of the first node.
        b: Name of the second node.
        G: Conductance [W/K].
    """

    a: str
    b: str
    G: float


@dataclass(frozen=True)
class RadiativeLink:
    """Radiative link: Q_a->b = sigma * R * (T_a^4 - T_b^4).

    Attributes:
        a: Name of the first node.
        b: Name of the second node.
        R: Radiative exchange factor [m^2], i.e. effective emissivity times
            area times view factor (e.g. eps * A * F for a small surface).
    """

    a: str
    b: str
    R: float


def _check_finite(label: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")


def _check_temperature(label: str, T: float) -> None:
    _check_finite(label, T)
    if T < 0.0:
        raise ValueError(f"{label} must be in kelvin (>= 0), got {T!r}")


class Model:
    """Container for nodes and links, with input validation.

    Nodes are indexed in insertion order; this index is the position of the
    node in every temperature array used by the solvers.
    """

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.conductors: list[Conductor] = []
        self.radiative_links: list[RadiativeLink] = []
        self._index: dict[str, int] = {}
        self._surfaces: list[object] = []  # external surfaces added so far

    # --- building -------------------------------------------------------

    def add_node(self, name: str, capacitance: float, T0: float, q: float = 0.0) -> Node:
        """Add a diffusion node with capacitance [J/K], initial T0 [K] and load q [W]."""
        _check_finite(f"capacitance of {name!r}", capacitance)
        if capacitance <= 0.0:
            raise ValueError(f"capacitance of {name!r} must be > 0, got {capacitance!r}")
        _check_temperature(f"T0 of {name!r}", T0)
        check_kelvin(f"T0 of {name!r}", T0, 2)
        _check_finite(f"q of {name!r}", q)
        return self._add(Node(name, capacitance, T0, q, boundary=False))

    def add_boundary(self, name: str, T: float) -> Node:
        """Add a boundary node held at fixed temperature T [K]."""
        _check_temperature(f"T of {name!r}", T)
        check_kelvin(f"T of {name!r}", T, 2, sink=True)
        return self._add(Node(name, math.inf, T, 0.0, boundary=True))

    def add_conductor(self, a: str, b: str, G: float) -> Conductor:
        """Connect nodes a and b with a linear conductance G [W/K]."""
        self._check_link(a, b)
        _check_finite(f"G({a}, {b})", G)
        if G <= 0.0:
            raise ValueError(f"G({a}, {b}) must be > 0, got {G!r}")
        link = Conductor(a, b, G)
        self.conductors.append(link)
        return link

    def add_radiative_link(self, a: str, b: str, R: float) -> RadiativeLink:
        """Connect nodes a and b with a radiative exchange factor R [m^2]."""
        self._check_link(a, b)
        _check_finite(f"R({a}, {b})", R)
        if R <= 0.0:
            raise ValueError(f"R({a}, {b}) must be > 0, got {R!r}")
        link = RadiativeLink(a, b, R)
        self.radiative_links.append(link)
        return link

    # --- queries --------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        """Total number of nodes, boundaries included."""
        return len(self.nodes)

    def index(self, name: str) -> int:
        """Position of node ``name`` in temperature arrays."""
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(f"unknown node {name!r}") from None

    def initial_temperatures(self) -> NDArray[np.float64]:
        """T0 of every node [K]."""
        return np.array([n.T0 for n in self.nodes], dtype=np.float64)

    def capacitances(self) -> NDArray[np.float64]:
        """Capacitance of every node [J/K]; ``inf`` for boundary nodes."""
        return np.array([n.capacitance for n in self.nodes], dtype=np.float64)

    def loads(self) -> NDArray[np.float64]:
        """Internal heat load of every node [W]."""
        return np.array([n.q for n in self.nodes], dtype=np.float64)

    def boundary_mask(self) -> NDArray[np.bool_]:
        """True where the node is a boundary node."""
        return np.array([n.boundary for n in self.nodes], dtype=np.bool_)

    # --- internals ------------------------------------------------------

    def _add(self, node: Node) -> Node:
        if node.name in self._index:
            raise ValueError(f"duplicate node name {node.name!r}")
        self._index[node.name] = len(self.nodes)
        self.nodes.append(node)
        return node

    def _check_link(self, a: str, b: str) -> None:
        self.index(a)
        self.index(b)
        if a == b:
            raise ValueError(f"a link must join two different nodes, got {a!r} twice")


def load_model_yaml(path: str | Path) -> Model:
    """Load a version 1 thermal network from a UTF-8 YAML file (D-031).

    Node order sets the temperature array order. See examples/three_node_mixed.yaml
    for units and fields. Specify time histories and orbital loads in Python.

    Raises:
        ImportError: If the optional yaml extra is missing.
        ValueError: If the document or thermal model is invalid.
        OSError: If the file cannot be read.
    """
    try:
        from thermal_network._yaml import read_network
    except ModuleNotFoundError as exc:
        if exc.name != "yaml":
            raise
        raise ImportError("YAML input requires PyYAML. Install 'thermal-network[yaml]'.") from exc
    return read_network(path)


def grey_body_R(
    emissivity_a: float, area_a: float, emissivity_b: float, area_b: float, F_ab: float
) -> float:
    """Radiative exchange factor R [m^2] between two diffuse grey surfaces (D-020).

    For a two-surface enclosure (or two surfaces whose exchange with others
    can be neglected) the net heat is Q = sigma R (T_a^4 - T_b^4) with

        1 / R = (1 - eps_a) / (eps_a A_a) + 1 / (A_a F_ab) + (1 - eps_b) / (eps_b A_b).

    ``eps_a * A_a * F_ab`` alone assumes surface b is black and overestimates
    the exchange (by 20 % for two large parallel plates with eps = 0.8).

    In an enclosure of more than two surfaces this is an approximation: it
    treats the pair as if it formed an enclosure on its own, while the other
    surfaces absorb and re-reflect part of the radiation. In an empty box of
    0.10 x 0.10 x 0.34 m with eps = 0.86 it gives 10-12 % more than the full
    radiosity solution (D-020); use ``radiosity_R`` or ``add_enclosure``
    there (D-024).
    """
    values = {"emissivity_a": emissivity_a, "emissivity_b": emissivity_b}
    for name, eps in values.items():
        if not (math.isfinite(eps) and 0.0 < eps <= 1.0):
            raise ValueError(f"{name} must be in (0, 1], got {eps!r}")
    for name, value in {"area_a": area_a, "area_b": area_b, "F_ab": F_ab}.items():
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    check_area("the larger area", max(area_a, area_b), 2)
    if F_ab > 1.0:
        raise ValueError(f"F_ab must be <= 1, got {F_ab!r}")
    F_ba = area_a * F_ab / area_b  # reciprocity
    if F_ba > 1.0 + 1e-9:
        raise ValueError(
            f"A_a F_ab = {area_a * F_ab!r} m^2 needs F_ba = {F_ba!r} > 1: impossible geometry"
        )
    resistance = (
        (1.0 - emissivity_a) / (emissivity_a * area_a)
        + 1.0 / (area_a * F_ab)
        + (1.0 - emissivity_b) / (emissivity_b * area_b)
    )
    return 1.0 / resistance
