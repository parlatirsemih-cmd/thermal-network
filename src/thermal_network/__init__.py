"""thermal-network: code-first lumped-parameter thermal solver."""

from thermal_network._checks import InputWarning
from thermal_network.attitude import Attitude
from thermal_network.correlation import (
    FitParameter,
    FitResult,
    Residual,
    evaluate_thermal_run,
    fit_thermal_run,
)
from thermal_network.design_environments import averaging_time, design_environments
from thermal_network.emissivity import hemispherical_emissivity
from thermal_network.environment import (
    Environment,
    Surface,
    albedo_view_factor,
    earth_view_factor,
    orbital_loads,
)
from thermal_network.heat_flows import HeatFlows, LinkHeat, NodeHeat, heat_flows, periodic_error
from thermal_network.loads import LoadTable
from thermal_network.measurements import Observation, ThermalRun, read_thermal_csv
from thermal_network.mission import (
    Cutoff,
    Heater,
    MissionCase,
    MissionMode,
    MissionResult,
    MissionSpan,
    solve_mission,
)
from thermal_network.model import (
    Conductor,
    Model,
    Node,
    RadiativeLink,
    grey_body_R,
    load_model_yaml,
)
from thermal_network.orbit import CircularOrbit, sso_beta_deg, sso_inclination
from thermal_network.periodic import solve_periodic
from thermal_network.radiosity import add_enclosure, radiosity_R
from thermal_network.requirements import Allowance, Assessment, Requirement, assess, governing_case
from thermal_network.solvers import SIGMA, jacobian, net_heat, solve_steady, solve_transient
from thermal_network.uncertainty import UniformInput, linearized_uncertainty, monte_carlo
from thermal_network.view_factors import (
    Rectangle,
    box_rectangles,
    box_view_factors,
    monte_carlo_view_factors,
    parallel_rectangles,
    perpendicular_rectangles,
)

__all__ = [
    "Allowance",
    "Assessment",
    "Attitude",
    "SIGMA",
    "CircularOrbit",
    "Conductor",
    "Cutoff",
    "Environment",
    "FitParameter",
    "FitResult",
    "HeatFlows",
    "Heater",
    "InputWarning",
    "LinkHeat",
    "LoadTable",
    "MissionCase",
    "MissionMode",
    "MissionResult",
    "MissionSpan",
    "Model",
    "Node",
    "NodeHeat",
    "Observation",
    "RadiativeLink",
    "Rectangle",
    "Requirement",
    "Residual",
    "Surface",
    "ThermalRun",
    "UniformInput",
    "add_enclosure",
    "albedo_view_factor",
    "assess",
    "averaging_time",
    "box_rectangles",
    "box_view_factors",
    "design_environments",
    "earth_view_factor",
    "evaluate_thermal_run",
    "fit_thermal_run",
    "governing_case",
    "grey_body_R",
    "heat_flows",
    "hemispherical_emissivity",
    "jacobian",
    "linearized_uncertainty",
    "load_model_yaml",
    "monte_carlo",
    "monte_carlo_view_factors",
    "net_heat",
    "orbital_loads",
    "parallel_rectangles",
    "periodic_error",
    "perpendicular_rectangles",
    "radiosity_R",
    "read_thermal_csv",
    "solve_mission",
    "solve_periodic",
    "solve_steady",
    "solve_transient",
    "sso_beta_deg",
    "sso_inclination",
]

__version__ = "0.3.0"
