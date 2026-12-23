"""Illustrative 3U battery heater in the selected cold and hot cases (D-039).

Run from the checkout with python examples/cubesat_heater.py (a few minutes).
The heater is a design study. Its power, band and sampling are assumptions.
The cells deliver the heater's electricity too, so its average draw is found
by repeating the run (D-039).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from cubesat_3u import LOAD_W, build, case_table, steady_start, unit_tables
from cubesat_3u_data import value

from thermal_network import (
    CircularOrbit,
    Heater,
    LoadTable,
    MissionCase,
    MissionMode,
    Model,
    design_environments,
    heat_flows,
    solve_mission,
)

CASES = {"cold_olr": 0.0, "hot_olr": -70.218}  # beta [deg], the battery's extremes (D-020)
AVERAGING = 1800.0  # s
STARTUP, AVERAGED = 16, 16  # orbits
ZERO_C = 273.15
TOL_DRAW = 0.02  # W, accepted change of the average heater draw between two runs
HEATER = Heater(
    "battery heater",
    node="battery",
    sensor="battery",
    power_w=3.0,
    on_below_k=ZERO_C + 2.0,
    off_above_k=ZERO_C + 5.0,
    sample_s=60.0,
)


Loads = Callable[[float], LoadTable]


def scenario(name: str) -> tuple[Model, Loads, float]:
    """Model at its orbit-mean steady state, period, and the external loads as
    a function of the average electrical draw of the heater [W]."""
    orbit = CircularOrbit(value("altitude"), CASES[name])
    env = design_environments(value("inclination"), AVERAGING)[name]
    units = unit_tables(orbit)

    def loads(heater_w: float) -> LoadTable:
        return case_table(units, env, load_w=LOAD_W + heater_w)

    return build(steady_start(loads(0.0), orbit.period)), loads, orbit.period


def study(
    model: Model, loads: Loads, period: float, heater: Heater, steps: int = 360
) -> dict[str, float]:
    """Extremes [degC] and heater energy [Wh per orbit] after the startup orbits."""
    case = MissionCase(period, (MissionMode(0, "constant power"),), repeats=STARTUP + 2 * AVERAGED)
    draw = 0.0 if heater.fault == "off" else heater.power_w
    for _ in range(10):
        table = loads(draw)
        run = solve_mission(model, case, period / steps, table, [heater])
        wh = [
            heat_flows(model, run, table, k).heater_j[heater.name] / 3600
            for k in range(case.repeats)
        ]
        previous, draw = draw, float(np.mean(wh[STARTUP:])) * 3600 / period
        if abs(draw - previous) <= TOL_DRAW:
            break
    else:
        raise RuntimeError("the average heater draw did not settle in 10 runs")
    first = next(s.first for s in run.spans if s.cycle == STARTUP)
    result = {
        "wh": float(np.mean(wh[STARTUP:])),
        "wh_first_half": float(np.mean(wh[STARTUP : STARTUP + AVERAGED])),
        "wh_second_half": float(np.mean(wh[STARTUP + AVERAGED :])),
        "wh_lowest": min(wh[STARTUP:]),
        "wh_highest": max(wh[STARTUP:]),
    }
    for node in ("battery", "stack"):
        T = run.T[first:, model.index(node)] - ZERO_C
        result[node + "_min"], result[node + "_max"] = float(T.min()), float(T.max())
    return result


def main() -> None:
    limits = value("limit_battery"), value("limit_battery_max")
    print(f"Battery limits {limits[0]:g} to {limits[1]:g} degC, all inputs illustrative.")
    print("case      heater            battery [degC]    stack [degC]      Wh/orbit  duty")
    setups = {name: scenario(name) for name in CASES}
    variants = [
        ("none", replace(HEATER, fault="off")),
        ("3.0 W thermostat", HEATER),
        ("3.0 W stuck on", replace(HEATER, fault="on")),
    ]
    for name, setup in setups.items():
        for label, heater in variants:
            r = study(*setup, heater)
            duty = r["wh"] * 3600 / (heater.power_w * setup[2])
            print(
                f"{name:9s} {label:17s} {r['battery_min']:6.2f} to {r['battery_max']:6.2f}  "
                f"{r['stack_min']:6.2f} to {r['stack_max']:6.2f}  {r['wh']:8.3f}  {duty:.3f}"
            )

    print("\nCold case, orbit averages of two successive blocks of 16 orbits:")
    for label, heater, steps in (
        ("1.5 W", replace(HEATER, power_w=1.5), 360),
        ("2.0 W", replace(HEATER, power_w=2.0), 360),
        ("2.5 W", replace(HEATER, power_w=2.5), 360),
        ("3.0 W", HEATER, 360),
        ("3.0 W, P/720", HEATER, 720),
        ("3.0 W, 10 s", replace(HEATER, sample_s=10.0), 360),
    ):
        r = study(*setups["cold_olr"], heater, steps)
        duty = r["wh"] * 3600 / (heater.power_w * setups["cold_olr"][2])
        print(
            f"{label:13s} {r['wh_first_half']:.3f}, {r['wh_second_half']:.3f} Wh/orbit, "
            f"duty {duty:.2f}, "
            f"single orbits {r['wh_lowest']:.3f} to {r['wh_highest']:.3f}, "
            f"battery {r['battery_min']:.2f} to {r['battery_max']:.2f} degC"
        )


if __name__ == "__main__":
    main()
