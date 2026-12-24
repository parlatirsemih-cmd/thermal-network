"""Input data of the 3U CubeSat example, each value with its source.

Every value is a ``Datum`` with a source: a citation, or ``ILLUSTRATIVE``
for values chosen for the example (to be verified before any real use).
tests/test_example_cubesat.py checks that no value is without one.

Sources:
- KAUDER: L. Kauder, "Spacecraft Thermal Control Coatings References",
  NASA/TP-2005-212792, NASA GSFC, December 2005. The tables give the solar
  absorptance alpha_s and the NORMAL emittance eps_n. ``coating`` converts the
  latter to the hemispherical emittance that the network needs (D-052).
- AFRL: I. Foster, "Small Satellite Thermal Modeling Guide", Air Force Research
  Laboratory, July 2022 (DTIC AD1170386), a 3U CubeSat. Table 4.5 (p. 55) gives
  the heat loads per unit, Table 3.21 (p. 44) the masses. The battery node gets
  the row of the electrical power system, which includes the batteries. The
  antenna, 0.04 W, is counted with the transceiver. Table 4.6 (p. 55) gives the
  temperature limits. The guide calls those of the payload arbitrary.
- ISISPACE: product pages, read on 2026-12-23. The AFRL model is built from products
  of this company, so they are the first source of its limits. The company has no part
  in this project.
  "ISIS On Board Computer" (isispace.nl/?p=2263): -25 to +65 degC, 0.4 W.
  "VHF uplink/UHF downlink Full Duplex Transceiver" (isispace.nl/?p=2381):
  -20 to +60 degC, 0.48 W receiving, 4 W transmitting.
  "iMTQ Magnetorquer Board" (isispace.nl/?p=2384): -40 to +70 degC, 196 g, below 1.2 W.
  "Satellite Solar Panels" (isispace.nl/product/small-satellite-solar-panels):
  -40 to +80 degC, cells of 30 %, 1.2 to 2.0 mm thick.
  "Compact Electrical Power System" (isispace.nl/product/compact-electrical-power-system),
  read on 2026-12-24: 45 Wh for the pack of four cells. Its data sheet ISIS-ICEPS2-DSH-0001,
  issue 1.2, July 2024, p. 7: -40 to +85 degC for the board without the battery. The battery
  has the limits of GOMSPACE: 0 to 45 degC charging (up to 800 mA below 10 degC), -20 to
  60 degC discharging.
  isispace.nl/wp-content/uploads/2025/01/ISIS-ICEPS2-DSH-0001-ICEPS2_Datasheet-01_02.pdf
- GOMSPACE: "NanoPower Battery 3500 mAh", data sheet DS 1076871, revision 1.0.0,
  January 2026, Table 2.1: one lithium-ion cell for small satellites.
- KALITA: H. Kalita et al., "Design and Analysis of a Mechanical Hopping Mechanism Suited
  for Exploring Low-gravity Environments", IEEE Aerospace Conference 2020, p. 4: 100 g for
  the power board NanoPower P31u of GomSpace.
  www.spacetrex.arizona.edu/IEEE_Aero_2020_kalita2x.pdf
- ENDUROSAT: product catalogue of February 2022, table of the solar panels: 7 cells on
  the panel of a 3U, 2 cells on that of a 1U, which has the size of an end face.
  endurosat.com/wp-content/uploads/2022/02/Endurosat_Product_Catalogue_02_22.pdf
- AZUR: AZUR SPACE, data sheet "TJ 3G30-Advanced (8x8)", BDB 00010892-01-00: 60.35 cm^2
  for a cell of 80 x 80 mm (p. 2). A cell of 40 x 80 mm is half of it.
  azurspace.com/media/uploads/file_links/file/bdb_00010892-01-00_tj3g30-advanced_8x8.pdf
- KYSAT: B. Molton, "KySat-2 Electrical Power System Design and Analysis", MSc thesis,
  Morehead State University, 2013. Table A.1 (p. 60): conversion efficiency of 0.8 in the
  power budget, in sunlight and in eclipse. Tables 4.1 and 4.2 (pp. 45-46), measured: the
  converters alone reach 0.69 and 0.76 at 0.1 A, 0.86 and 0.89 at 1 A (3.3 V and 5 V).
  scholarworks.moreheadstate.edu/msu_theses_dissertations/83
- MEIJERING: F. Meijering, "Modular Thermal Analysis for CubeSats and PocketQubes", MSc
  thesis, TU Delft, 2024, p. 71: 0.9 for the converter between cells and battery.
  repository.tudelft.nl/record/uuid:74339e69-0fdb-4ce9-96d1-a909e729fb96
- DELFT: D. Patadia, "Reduced Thermal Modeling and Material Property Database for
  CubeSat Thermal Analysis", MSc thesis, TU Delft, April 2026, section 5.4
  (pp. 56-59): heat flow between two boards in vacuum. 0.04 W/K for four
  spacers and one connector together, 0.01 to 0.1 W/K with the measurement errors.
- NIST: NIST Cryogenic Materials Property Database, "6061-T6 Aluminum" and "Ti 6Al 4V"
  (trc.nist.gov/cryogenics/materials), log-polynomial fits valid 4-300 K (titanium
  20-300 K, error 2 %);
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

from thermal_network import hemispherical_emissivity

ILLUSTRATIVE = "illustrative, to be verified"


@dataclass(frozen=True)
class Datum:
    value: float
    source: str


def coating(normal: float, source: str, *, metal: bool = False) -> Datum:
    """Hemispherical emissivity of a coating with a tabulated normal one."""
    eps = hemispherical_emissivity(normal, metal=metal)
    return Datum(eps, f"{source}, normal {normal}, converted (D-052)")


def unit(name: str) -> str:
    """Unit of an entry of DATA. Raises KeyError for a name without a rule."""
    if name in UNITS:
        return UNITS[name]
    if name.startswith("G_"):
        return "W/K"
    if name.startswith("t_"):
        return "m"
    return "degC" if "limit_" in name else UNITS[name.rsplit("_", 1)[-1]]


UNITS = {
    # full names
    "al_density": "kg/m^3",
    "al_conductivity": "W/(m K)",
    "al_specific_heat": "J/(kg K)",
    "battery_specific_heat": "J/(kg K)",
    "battery_eps_eff": "1",
    "altitude": "m",
    "inclination": "deg",
    "obliquity": "deg",
    "ti_conductivity": "W/(m K)",
    "cell_area": "m^2",
    "battery_energy": "W h",
    # last words
    **dict.fromkeys(("length", "width", "side", "size", "thickness", "diameter"), "m"),
    **dict.fromkeys(("alpha", "eps", "efficiency"), "1"),
    "mass": "kg",
    "power": "W",
}


def _nist_fit(T: float, coefficients: tuple[float, ...]) -> float:
    """NIST form: log10(y) = sum_i c_i (log10 T)^i."""
    x = math.log10(T)
    return float(10.0 ** sum(c * x**i for i, c in enumerate(coefficients)))


NIST_K_6061 = (0.07918, 1.0957, -0.07277, 0.08084, 0.02803, -0.09464, 0.04179, -0.00571, 0.0)
NIST_CP_6061 = (46.6467, -314.292, 866.662, -1298.3, 1162.27, -637.795, 210.351, -38.3094, 2.96344)
NIST_K_TI = (
    -5107.8774, 19240.422, -30789.064, 27134.756, -14226.379, 4438.2154, -763.07767, 55.796592,
)  # fmt: skip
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
    "cell_eps": coating(0.82, "KAUDER Table 4.7 (p. 46), TRW Solar Cell"),
    "end_alpha": Datum(0.43, "KAUDER Table 4.4 (p. 43), clear anodize Type 2 Class 1"),
    "end_eps": coating(0.67, "KAUDER Table 4.4 (p. 43), clear anodize Type 2 Class 1"),
    "inner_eps": coating(0.86, "KAUDER Table 4.4 (p. 43), black anodize with sealer 1.5 mils"),
    # coatings of the design study (D-047). On p. 49 the values stand one line above
    # their names, so the first tape's values are next to the heading "Tapes".
    "white_alpha": Datum(0.26, "KAUDER Table 4.2 (p. 41), Aeroglaze A276"),
    "white_eps": coating(0.88, "KAUDER Table 4.2 (p. 41), Aeroglaze A276"),
    "teflon_alpha": Datum(0.08, "KAUDER Table 4.9 (p. 49), Teflon, silver backing, 5 mil"),
    "teflon_eps": coating(0.81, "KAUDER Table 4.9 (p. 49), Teflon, silver backing, 5 mil"),
    "teflon2_alpha": Datum(0.08, "KAUDER Table 4.9 (p. 49), Teflon, silver backing, 2 mil"),
    "teflon2_eps": coating(0.68, "KAUDER Table 4.9 (p. 49), Teflon, silver backing, 2 mil"),
    "hard_alpha": Datum(0.90, "KAUDER Table 4.4 (p. 43), Hard Anodize, Aluminum 6061-T6"),
    "hard_eps": coating(0.86, "KAUDER Table 4.4 (p. 43), Hard Anodize, Aluminum 6061-T6"),
    "bright_eps": coating(0.14, "KAUDER Table 4.5 (p. 44), Alodyne Aluminum 6061-T2", metal=True),
    "foil_eps": coating(0.03, "KAUDER Table 4.9 (p. 49), 425-3M Aluminum Foil tape", metal=True),
    # upper limit of the electrical output (D-020, D-046)
    "cell_efficiency": Datum(0.30, "ISISPACE, solar panels, and AFRL p. 27"),
    "cell_area": Datum(60.35e-4 / 2, "AZUR, half of a cell of 8 x 8 cm"),  # m^2, one cell
    # electricity that reaches the loads / electricity that leaves the cells (D-053)
    "path_efficiency": Datum(0.80, "KYSAT Table A.1; MEIJERING p. 71 times KYSAT Tables 4.1, 4.2"),
    # --- internal units
    "stack_mass": Datum(0.8, ILLUSTRATIVE),  # kg; specific heat taken as aluminium's
    "stack_power": Datum(2.0, ILLUSTRATIVE),  # W
    "stack_size": Datum(0.08, ILLUSTRATIVE),  # m, square cross-section
    "stack_length": Datum(0.25, ILLUSTRATIVE),  # m
    "battery_mass": Datum(0.25, ILLUSTRATIVE),  # kg, about one pack of four cells
    "battery_specific_heat": Datum(1000.0, ILLUSTRATIVE),  # J/(kg K)
    "battery_power": Datum(0.3, ILLUSTRATIVE),  # W
    # battery pack inside the stack: its whole surface radiates to the boards (D-041)
    "battery_side": Datum(0.09, ILLUSTRATIVE),  # m, square pack
    "battery_thickness": Datum(0.02, ILLUSTRATIVE),  # m
    "battery_eps_eff": Datum(0.75, ILLUSTRATIVE),  # pack and boards together, view factor 1
    "battery_energy": Datum(45.0, "ISISPACE, power system, four cells"),  # W h, full pack
    # --- the stack as five units, examples/cubesat_boards.py (D-044, D-053)
    "payload_length": Datum(0.13, ILLUSTRATIVE),  # m along x, adds up to stack_length
    "converter_length": Datum(0.03, ILLUSTRATIVE),
    "obc_length": Datum(0.03, ILLUSTRATIVE),
    "transceiver_length": Datum(0.03, ILLUSTRATIVE),
    "magnetorquer_length": Datum(0.03, ILLUSTRATIVE),
    "payload_mass": Datum(1.000, "AFRL Table 3.21"),  # kg, only the proportions are used
    "converter_mass": Datum(0.100, "KALITA, power board P31u"),
    "obc_mass": Datum(0.096, "AFRL Table 3.21"),
    "transceiver_mass": Datum(0.078, "AFRL Table 3.21"),
    "magnetorquer_mass": Datum(0.196, "AFRL Table 3.21"),
    "board_side": Datum(0.09, "AFRL p. 33, transceiver board of 9 x 9 cm"),  # m
    # the guide does not say whether this is a normal or a hemispherical value
    "board_eps": Datum(0.90, "AFRL Table 3.23 (p. 45), PCB 4.6 % Cu"),
    "G_boards": Datum(0.04, "DELFT section 5.4, spacers and connector of one gap"),  # W/K
    # --- power per unit and operating mode (D-040, D-044) [W]
    "hot_payload_power": Datum(2.00, "AFRL Table 4.5, hot operational, 4.25 W in total"),
    "hot_obc_power": Datum(0.40, "AFRL Table 4.5, hot operational"),
    "hot_transceiver_power": Datum(0.52, "AFRL Table 4.5, hot operational, with the antenna"),
    "hot_magnetorquer_power": Datum(1.20, "AFRL Table 4.5, hot operational"),
    "hot_battery_power": Datum(0.13, "AFRL Table 4.5, hot operational, EPS row"),
    "transmit_payload_power": Datum(0.00, "AFRL Table 4.5, hot transmit, 5.77 W in total"),
    "transmit_obc_power": Datum(0.40, "AFRL Table 4.5, hot transmit"),
    "transmit_transceiver_power": Datum(4.04, "AFRL Table 4.5, hot transmit, with the antenna"),
    "transmit_magnetorquer_power": Datum(1.20, "AFRL Table 4.5, hot transmit"),
    "transmit_battery_power": Datum(0.13, "AFRL Table 4.5, hot transmit, EPS row"),
    "cold_payload_power": Datum(0.00, "AFRL Table 4.5, cold operational, 2.25 W in total"),
    "cold_obc_power": Datum(0.40, "AFRL Table 4.5, cold operational"),
    "cold_transceiver_power": Datum(0.52, "AFRL Table 4.5, cold operational, with the antenna"),
    "cold_magnetorquer_power": Datum(1.20, "AFRL Table 4.5, cold operational"),
    "cold_battery_power": Datum(0.13, "AFRL Table 4.5, cold operational, EPS row"),
    "survival_payload_power": Datum(0.00, "AFRL Table 4.5, cold survival, 0.59 W in total"),
    "survival_obc_power": Datum(0.40, "AFRL Table 4.5, cold survival"),
    "survival_transceiver_power": Datum(0.00, "AFRL Table 4.5, cold survival"),
    "survival_magnetorquer_power": Datum(0.18, "AFRL Table 4.5, cold survival"),
    "survival_battery_power": Datum(0.01, "AFRL Table 4.5, cold survival, EPS row"),
    # --- conductances [W/K]
    "G_contact_long_edge": Datum(0.5, ILLUSTRATIVE),  # joint along a 0.34 m edge
    "G_contact_short_edge": Datum(0.15, ILLUSTRATIVE),  # joint along a 0.10 m edge
    "G_stack_end_face": Datum(0.3, ILLUSTRATIVE),  # stack to each end face (mounting)
    "G_battery_stack": Datum(0.05, ILLUSTRATIVE),  # weak on purpose: a slow mode
    # four standoffs under the payload (D-053)
    "ti_conductivity": Datum(_nist_fit(293.15, NIST_K_TI), "NIST, Ti 6Al 4V, fit at 293.15 K"),
    "standoff_diameter": Datum(6e-3, ILLUSTRATIVE),  # m, solid rod
    # --- operating limits (D-046) [degC]
    "limit_long_face": Datum(-40.0, "ISISPACE, solar panels, and AFRL Table 4.6"),
    "limit_long_face_max": Datum(80.0, "ISISPACE, solar panels"),
    "limit_end_face": Datum(-40.0, "AFRL Table 4.6, structure"),
    "limit_end_face_max": Datum(80.0, "AFRL Table 4.6, structure"),
    "limit_payload": Datum(-10.0, "AFRL Table 4.6, payload, chosen arbitrarily there"),
    "limit_payload_max": Datum(50.0, "AFRL Table 4.6, payload, chosen arbitrarily there"),
    "limit_converter": Datum(-40.0, "ISISPACE, power system, p. 7"),
    "limit_converter_max": Datum(85.0, "ISISPACE, power system, p. 7"),
    "limit_obc": Datum(-25.0, "ISISPACE, computer, and AFRL Table 4.6"),
    "limit_obc_max": Datum(65.0, "ISISPACE, computer, and AFRL Table 4.6"),
    "limit_transceiver": Datum(-20.0, "ISISPACE, transceiver, and AFRL Table 4.6"),
    "limit_transceiver_max": Datum(60.0, "ISISPACE, transceiver, and AFRL Table 4.6"),
    "limit_magnetorquer": Datum(-40.0, "ISISPACE, magnetorquer, and AFRL Table 4.6"),
    "limit_magnetorquer_max": Datum(70.0, "ISISPACE, magnetorquer, and AFRL Table 4.6"),
    "limit_battery": Datum(0.0, "GOMSPACE Table 2.1, charging"),
    "limit_battery_max": Datum(45.0, "GOMSPACE Table 2.1, charging"),
    "limit_stack": Datum(-20.0, ILLUSTRATIVE),  # one node for all electronics
    "limit_stack_max": Datum(50.0, ILLUSTRATIVE),
    # --- survival limits, where one is published [degC]
    "survival_limit_payload": Datum(-10.0, "AFRL Table 4.6, payload, chosen arbitrarily there"),
    "survival_limit_payload_max": Datum(75.0, "AFRL Table 4.6, payload, chosen arbitrarily there"),
    # an orbit that repeats charges the battery every time, so the charging limits hold (D-053)
    "survival_limit_battery": Datum(0.0, "GOMSPACE Table 2.1, charging"),
    "survival_limit_battery_max": Datum(45.0, "GOMSPACE Table 2.1, charging"),
    # --- orbit
    "altitude": Datum(400e3, ILLUSTRATIVE),  # m
    "inclination": Datum(51.6, ILLUSTRATIVE),  # deg
    "obliquity": Datum(23.4393, "IAU 2006 obliquity of the ecliptic, 84381.406 arcsec"),
}  # fmt: skip


def value(name: str) -> float:
    return DATA[name].value
