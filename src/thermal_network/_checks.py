"""Warnings for inputs that are valid numbers but probably mistakes (D-048).

Each check has a legitimate exception, a cryogenic node for example, so none of
them is an error. Silence them with the standard library:
warnings.filterwarnings("ignore", category=InputWarning).
"""

from __future__ import annotations

import math
import warnings

COLDEST_USUAL_K = 70.0  # just below a shroud with liquid nitrogen (77 K)
COLD_SINK_K = 5.0  # deep space (2.7 K) and liquid helium (4.2 K)
LARGEST_USUAL_M2 = 10.0  # the panel of a small satellite is well below


class InputWarning(UserWarning):
    """An input that is allowed, but looks like a wrong unit or a forgotten call."""


def warn(message: str, stacklevel: int) -> None:
    """stacklevel counts from the function that calls this one, which is 1."""
    warnings.warn(message, InputWarning, stacklevel=stacklevel + 1)


def check_kelvin(label: str, T: float, stacklevel: int, *, sink: bool = False) -> None:
    """Warn if a temperature [K] looks like degrees Celsius. A sink may be near 0 K."""
    if T < COLDEST_USUAL_K and not (sink and T <= COLD_SINK_K):
        warn(
            f"{label} is {T:g} K ({T - 273.15:g} degC). Temperatures are in kelvin: "
            f"{T:g} degC is {T + 273.15:g} K",
            stacklevel + 1,
        )


def check_area(label: str, area: float, stacklevel: int) -> None:
    """Warn if an area [m^2] looks like square centimetres or millimetres."""
    if area > LARGEST_USUAL_M2:
        warn(
            f"{label} is {area:g} m^2. Areas are in m^2: {area:g} cm^2 is {area * 1e-4:g} m^2",
            stacklevel + 1,
        )


def check_degrees(label: str, angle: float, stacklevel: int) -> None:
    """Warn if an inclination [deg] looks like radians."""
    if 0.0 < angle <= math.pi:
        warn(
            f"{label} is {angle:g} deg, almost equatorial. Angles are in degrees: "
            f"{angle:g} rad is {math.degrees(angle):g} deg",
            stacklevel + 1,
        )
