"""Hot and cold design environments from NASA/TM-2001-211221 (D-017).

Source: B. J. Anderson, C. G. Justus, G. W. Batts, "Guidelines for the
Selection of Near-Earth Thermal Environment Parameters for Spacecraft Design",
NASA/TM-2001-211221, October 2001 (NTRS 20020004360; work of the US
Government, public use permitted). Tables 4.2.3-1 (low inclination, 0-30 deg),
4.2.3-2 (medium, >30-60 deg) and 4.2.3-3 (high, >60 deg): "engineering
extreme" albedo-OLR pairs (0.04 / 99.96 percentiles of ERBE data) for seven
averaging times. Albedo is the value at zero solar zenith angle; albedo and
OLR are referenced to the "top of atmosphere", R_E + 30 km.

Transcription: values copied from the page images of the tables (pages 15-17
of the TM) and checked a second time against the PDF by the repository owner.
Averaging times are taken from the table row headers (16, 128, 896 s, 30 min,
90 min, 6 h, 24 h). Note: the companion STEM user's guide
(NASA/TM-2001-211222, FAQ 2) lists "15 minutes (1800 sec)"; 1800 s is 30 min,
as in the tables.

Two OLR values (high inclination, maximum OLR, 6 h and 24 h; 221* and 217*)
carry footnote * of the TM, kept as ``DAYLIGHT_SSO_NOTE``: dark-side data are
included, so they may underestimate the maximum OLR for always-daylight
sun-synchronous orbits by about 15 W/m^2. The mean albedo and OLR below each
table are kept as ``MEANS``. Some columns do not change monotonically with the
averaging time (e.g. the albedo of the low-inclination maximum-OLR column at
30 min); this is how the TM prints them, not a transcription error.

Direct solar flux (not from the TM, D-017): 1360.8 W/m^2 (Kopp and Lean 2011,
Geophys. Res. Lett. 38, L01706) scaled by the TM's hot and cold ratios
1414/1367 and 1322/1367 (Earth-Sun distance +-1.7 %, flux +-3.4 %).
"""

from __future__ import annotations

from typing import Literal

from thermal_network._checks import check_degrees
from thermal_network.environment import Environment

SOURCE_ALTITUDE = 30e3  # m, "top of atmosphere" of the TM
SOLAR_MEAN = 1360.8  # W/m^2, Kopp and Lean (2011)
SOLAR_HOT = SOLAR_MEAN * 1414.0 / 1367.0  # 1407.6 W/m^2, perihelion
SOLAR_COLD = SOLAR_MEAN * 1322.0 / 1367.0  # 1316.0 W/m^2, aphelion

AVERAGING_TIMES = (16.0, 128.0, 896.0, 1800.0, 5400.0, 21600.0, 86400.0)  # s
CASES = ("cold_albedo", "cold_combined", "cold_olr", "hot_albedo", "hot_combined", "hot_olr")
Band = Literal["low", "medium", "high"]
Pair = tuple[float, float]  # (albedo at SZA = 0, OLR [W/m^2])

# TABLES[band][case] = one (albedo, OLR) pair per averaging time, in the order
# of AVERAGING_TIMES. Case names: cold/hot, then the extreme type of the TM
# column ("Minimum Albedo", "Combined Minimum", "Minimum OLR", ...).
TABLES: dict[str, dict[str, tuple[Pair, ...]]] = {
    "low": {  # Table 4.2.3-1
        "cold_albedo": ((0.06, 273), (0.06, 273), (0.07, 265), (0.08, 261), (0.11, 258), (0.14, 245), (0.16, 240)),
        "cold_combined": ((0.13, 225), (0.13, 226), (0.14, 227), (0.14, 228), (0.14, 228), (0.16, 232), (0.16, 235)),
        "cold_olr": ((0.40, 150), (0.38, 154), (0.33, 173), (0.30, 188), (0.25, 206), (0.19, 224), (0.18, 230)),
        "hot_albedo": ((0.43, 182), (0.42, 181), (0.37, 219), (0.33, 219), (0.28, 237), (0.23, 248), (0.22, 251)),
        "hot_combined": ((0.30, 298), (0.29, 295), (0.28, 291), (0.26, 284), (0.24, 275), (0.21, 264), (0.20, 260)),
        "hot_olr": ((0.22, 331), (0.22, 326), (0.22, 318), (0.17, 297), (0.20, 285), (0.19, 269), (0.19, 262)),
    },
    "medium": {  # Table 4.2.3-2
        "cold_albedo": ((0.06, 273), (0.06, 273), (0.08, 262), (0.12, 246), (0.16, 239), (0.18, 238), (0.19, 233)),
        "cold_combined": ((0.15, 213), (0.15, 213), (0.17, 217), (0.18, 217), (0.19, 218), (0.19, 221), (0.20, 223)),
        "cold_olr": ((0.40, 151), (0.38, 155), (0.34, 163), (0.27, 176), (0.30, 200), (0.31, 207), (0.25, 210)),
        "hot_albedo": ((0.48, 180), (0.47, 180), (0.36, 192), (0.34, 205), (0.31, 204), (0.31, 212), (0.28, 224)),
        "hot_combined": ((0.31, 267), (0.30, 265), (0.28, 258), (0.28, 261), (0.26, 257), (0.24, 248), (0.24, 247)),
        "hot_olr": ((0.21, 332), (0.22, 331), (0.22, 297), (0.21, 282), (0.22, 274), (0.21, 249), (0.21, 245)),
    },
    "high": {  # Table 4.2.3-3
        "cold_albedo": ((0.06, 273), (0.06, 273), (0.09, 264), (0.13, 246), (0.16, 231), (0.18, 231), (0.18, 231)),
        "cold_combined": ((0.16, 212), (0.16, 212), (0.17, 218), (0.18, 218), (0.19, 218), (0.20, 224), (0.20, 224)),
        "cold_olr": ((0.40, 108), (0.38, 111), (0.33, 148), (0.31, 175), (0.26, 193), (0.27, 202), (0.24, 205)),
        "hot_albedo": ((0.50, 180), (0.49, 184), (0.35, 202), (0.33, 204), (0.28, 214), (0.27, 218), (0.24, 224)),
        "hot_combined": ((0.32, 263), (0.31, 262), (0.28, 259), (0.27, 260), (0.26, 244), (0.24, 233), (0.23, 232)),
        "hot_olr": ((0.22, 332), (0.22, 331), (0.20, 294), (0.20, 284), (0.22, 250), (0.22, 221), (0.20, 217)),  # 221*, 217*: see DAYLIGHT_SSO_NOTE
    },
}  # fmt: skip

# Footnote * of Table 4.2.3-3, for the 6 h and 24 h maximum-OLR values (221, 217).
DAYLIGHT_SSO_NOTE = (
    "Dark side OLR data was included to reach these figures; thus they may underestimate "
    "the maximum to always-daylight sun synchronous satellites by perhaps 15 W/m^2."
)

# "Mean Albedo" and "Mean OLR" rows below each table: (albedo, OLR [W/m^2]).
MEANS: dict[str, Pair] = {"low": (0.18, 246), "medium": (0.22, 234), "high": (0.23, 211)}


def inclination_band(inclination_deg: float) -> Band:
    """TM band of an orbit inclination [deg], 0-180 (retrograde i maps to 180 - i)."""
    if not 0.0 <= inclination_deg <= 180.0:
        raise ValueError(f"inclination must be in [0, 180] deg, got {inclination_deg!r}")
    i = min(inclination_deg, 180.0 - inclination_deg)
    if i <= 30.0:
        return "low"
    if i <= 60.0:
        return "medium"
    return "high"


def averaging_time(tau: float, rule: Literal["conservative", "stem"] = "conservative") -> float:
    """Tabulated averaging time [s] for a thermal time constant ``tau`` [s].

    "conservative" (D-017): the longest tabulated time not longer than tau
    (16 s if tau is shorter); shorter averages give more extreme values.
    "stem": the next tabulated time not shorter than tau (24 h if tau is
    longer), as the STEM user's guide recommends (FAQ 1-2, 3.3.4).
    """
    if not tau > 0.0:
        raise ValueError(f"tau must be > 0 s, got {tau!r}")
    if rule == "conservative":
        return max((t for t in AVERAGING_TIMES if t <= tau), default=AVERAGING_TIMES[0])
    if rule == "stem":
        return min((t for t in AVERAGING_TIMES if t >= tau), default=AVERAGING_TIMES[-1])
    raise ValueError(f"rule must be 'conservative' or 'stem', got {rule!r}")


def design_environments(inclination_deg: float, averaging_time_s: float) -> dict[str, Environment]:
    """The six TM design environments (three cold, three hot) for an orbit.

    ``averaging_time_s`` must be one of ``AVERAGING_TIMES`` (see
    ``averaging_time``). Cold cases use the cold solar flux, hot cases the hot
    one; all use the 30 km source sphere and the SZA albedo correction.
    """
    if averaging_time_s not in AVERAGING_TIMES:
        raise ValueError(
            f"averaging time must be one of {AVERAGING_TIMES}, got {averaging_time_s!r}"
        )
    check_degrees("inclination_deg", inclination_deg, 2)
    k = AVERAGING_TIMES.index(averaging_time_s)
    table = TABLES[inclination_band(inclination_deg)]
    out = {}
    for case in CASES:
        albedo, olr = table[case][k]
        out[case] = Environment(
            solar_flux=SOLAR_COLD if case.startswith("cold") else SOLAR_HOT,
            earth_ir=float(olr),
            albedo=albedo,
            source_altitude=SOURCE_ALTITUDE,
            sza_correction=True,
        )
    return out
