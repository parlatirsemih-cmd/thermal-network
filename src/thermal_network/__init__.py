"""thermal-network: code-first lumped-parameter thermal solver."""

from thermal_network.model import Conductor, Model, Node, RadiativeLink
from thermal_network.solvers import SIGMA, net_heat, solve_steady, solve_transient

__all__ = [
    "SIGMA",
    "Conductor",
    "Model",
    "Node",
    "RadiativeLink",
    "net_heat",
    "solve_steady",
    "solve_transient",
]

__version__ = "0.0.1"
