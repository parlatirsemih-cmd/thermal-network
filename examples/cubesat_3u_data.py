"""Input data of the 3U CubeSat example, each value with its source.

Every value is a ``Datum`` with a source: a citation, or ``ILLUSTRATIVE``
for values chosen for the example (to be verified before any real use).
tests/test_example_cubesat.py checks that no value is without one.

Sources:
- KAUDER: L. Kauder, "Spacecraft Thermal Control Coatings References",
  NASA/TP-2005-212792, NASA GSFC, December 2005. The tables give the solar
  absorptance alpha_s and the NORMAL emittance eps_n; eps_n is used here as
  the hemispherical emittance, an approximation (for dielectric coatings the
  hemispherical value is typically a few percent lower).
- AFRL: I. Foster, "Small Satellite Thermal Modeling Guide", Air Force Research
  Laboratory, July 2022 (DTIC AD1170386), Table 4.5 (p. 54), heat loads of a 3U
  CubeSat. The battery node gets the row of the electrical power system, which
  includes the batteries, the stack gets the sum of all other rows.
- NIST: NIST Cryogenic Materials Property Database, "6061-T6 Aluminum"
  (trc.nist.gov/cryogenics/materials), log-polynomial fits valid 4-300 K;
  curve-fit error 0.5 % (conductivity) and 5 % (specific heat). Evaluated at
  293.15 K and used as constants. The specific-heat fit gives 943 J/(kg K)
  at 293 K, 5 % above pure aluminium in the NIST-JANAF tables (Al-002,
  crystal: 24.209 J/(mol K) at 298.15 K, i.e. 897 J/(kg K) with
  26.98 g/mol); the alloy may differ slightly. This is within the fit's
  stated error, but capacitances and time constants come out about 5 % high
  (D-020).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ILLUSTRATIVE = "illustrative, to be verified"


@dataclass(frozen=True)
class Datum:
    value: float
    source: str


def _nist_fit(T: float, coefficients: tuple[float, ...]) -> float:
    """NIST form: log10(y) = sum_i c_i (log10 T)^i."""
    x = math.log10(T)
    return float(10.0 ** sum(c * x**i for i, c in enumerate(coefficients)))


NIST_K_6061 = (0.07918, 1.0957, -0.07277, 0.08084, 0.02803, -0.09464, 0.04179, -0.00571, 0.0)
NIST_CP_6061 = (46.6467, -314.292, 866.662, -1298.3, 1162.27, -637.795, 210.351, -38.3094, 2.96344)
NIST_SOURCE = "NIST cryogenic materials database, 6061-T6, fit at 293.15 K"

DATA: dict[str, Datum] = {
    # --- geometry: 3U, body x = long axis (ram for nadir pointing) [m]
    "length": Datum(0.34, ILLUSTRATIVE),
    "width": Datum(0.10, ILLUSTRATIVE),
    "t_long_face": Datum(1.6e-3, ILLUSTRATIVE),  # panel thickness, cells' mass neglected
    "t_end_face": Datum(2.0e-3, ILLUSTRATIVE),
    # --- aluminium 6061-T6
    "al_density": Datum(2700.0, ILLUSTRATIVE),  # kg/m^3, not on the NIST page
    "al_conductivity": Datum(_nist_fit(293.15, NIST_K_6061), NIST_SOURCE),  # W/(m K)
    "al_specific_heat": Datum(_nist_fit(293.15, NIST_CP_6061), NIST_SOURCE),  # J/(kg K)
    # --- optical properties
    "cell_alpha": Datum(0.86, "KAUDER Table 4.7 (p. 46), TRW Solar Cell"),
    "cell_eps": Datum(0.82, "KAUDER Table 4.7 (p. 46), TRW Solar Cell, eps_n"),
    "end_alpha": Datum(0.43, "KAUDER Table 4.4 (p. 43), clear anodize Type 2 Class 1"),
    "end_eps": Datum(0.67, "KAUDER Table 4.4 (p. 43), clear anodize Type 2 Class 1, eps_n"),
    "inner_eps": Datum(0.86, "KAUDER Table 4.4 (p. 43), black anodize with sealer 1.5 mils, eps_n"),
    "cell_efficiency": Datum(0.25, ILLUSTRATIVE),  # upper limit of the electrical output (D-020)
    # --- internal units
    "stack_mass": Datum(0.8, ILLUSTRATIVE),  # kg; specific heat taken as aluminium's
    "stack_power": Datum(2.0, ILLUSTRATIVE),  # W
    "stack_size": Datum(0.08, ILLUSTRATIVE),  # m, square cross-section
    "stack_length": Datum(0.25, ILLUSTRATIVE),  # m
    "battery_mass": Datum(0.25, ILLUSTRATIVE),  # kg
    "battery_specific_heat": Datum(1000.0, ILLUSTRATIVE),  # J/(kg K)
    "battery_power": Datum(0.3, ILLUSTRATIVE),  # W
    # battery pack inside the stack: its whole surface radiates to the boards (D-041)
    "battery_side": Datum(0.09, ILLUSTRATIVE),  # m, square pack
    "battery_thickness": Datum(0.02, ILLUSTRATIVE),  # m
    "battery_eps_eff": Datum(0.75, ILLUSTRATIVE),  # pack and boards together, view factor 1
    # --- power per operating mode, examples/cubesat_cases.py only (D-040) [W]
    "hot_stack_power": Datum(4.12, "AFRL Table 4.5, hot case operational, 4.25 W in total"),
    "hot_battery_power": Datum(0.13, "AFRL Table 4.5, hot case operational, EPS row"),
    "cold_stack_power": Datum(2.12, "AFRL Table 4.5, cold case operational, 2.25 W in total"),
    "cold_battery_power": Datum(0.13, "AFRL Table 4.5, cold case operational, EPS row"),
    "survival_stack_power": Datum(0.58, "AFRL Table 4.5, cold case survival, 0.59 W in total"),
    "survival_battery_power": Datum(0.01, "AFRL Table 4.5, cold case survival, EPS row"),
    # --- conductances [W/K]
    "G_contact_long_edge": Datum(0.5, ILLUSTRATIVE),  # joint along a 0.34 m edge
    "G_contact_short_edge": Datum(0.15, ILLUSTRATIVE),  # joint along a 0.10 m edge
    "G_stack_end_face": Datum(0.3, ILLUSTRATIVE),  # stack to each end face (mounting)
    "G_battery_stack": Datum(0.05, ILLUSTRATIVE),  # weak on purpose: a slow mode
    # --- operating limits [degC]
    "limit_face": Datum(-40.0, ILLUSTRATIVE),
    "limit_face_max": Datum(85.0, ILLUSTRATIVE),
    "limit_stack": Datum(-20.0, ILLUSTRATIVE),
    "limit_stack_max": Datum(50.0, ILLUSTRATIVE),
    "limit_battery": Datum(0.0, ILLUSTRATIVE),
    "limit_battery_max": Datum(40.0, ILLUSTRATIVE),
    # --- orbit
    "altitude": Datum(400e3, ILLUSTRATIVE),  # m
    "inclination": Datum(51.6, ILLUSTRATIVE),  # deg
    "obliquity": Datum(23.4393, "IAU 2006 obliquity of the ecliptic, 84381.406 arcsec"),
}  # fmt: skip


def value(name: str) -> float:
    return DATA[name].value
