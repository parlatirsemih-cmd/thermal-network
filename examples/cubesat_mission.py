"""Illustrative 3U startup over two orbits, with a switched stack and battery.

Run from the checkout with python examples/cubesat_mission.py.
"""

from __future__ import annotations

import numpy as np
from cubesat_3u import NODES, build, case_table, unit_tables
from cubesat_3u_data import value

from thermal_network import CircularOrbit, Environment, MissionCase, MissionMode, solve_mission
from thermal_network.design_environments import MEANS, SOLAR_MEAN, SOURCE_ALTITUDE, inclination_band


def scenario(orbit: CircularOrbit) -> MissionCase:
    """Illustrative inputs only. Draw includes energy leaving the thermal model."""
    p = orbit.period
    entry, exit_ = orbit.eclipse_intervals(p)[0]
    return MissionCase(
        p,
        (
            MissionMode(0, "standby", {"stack": 1.0, "battery": 0.1}, electrical_w=1.1),
            MissionMode(300, "payload", {"stack": 4.0, "battery": 0.4}, electrical_w=4.4),
            MissionMode(entry, "safe", {"stack": 0.5, "battery": 0.1}, electrical_w=0.6),
            MissionMode(exit_, "downlink", {"stack": 3.0, "battery": 0.3}, electrical_w=5.3),
            MissionMode(exit_ + 120, "standby", {"stack": 1.0, "battery": 0.1}, electrical_w=1.1),
        ),
        eclipse_s=((entry, exit_),),
        repeats=2,
    )


def main() -> None:
    orbit = CircularOrbit(value("altitude"), 0.0)
    a, olr = MEANS[inclination_band(value("inclination"))]
    env = Environment(SOLAR_MEAN, olr, a, source_altitude=SOURCE_ALTITUDE, sza_correction=True)
    table = case_table(unit_tables(orbit), env, cold=False)
    model = build(dict.fromkeys(NODES, 280.0))
    case = scenario(orbit)
    print("3U startup, beta = 0 deg, T0 = 280 K, illustrative inputs only.")
    print("No periodic convergence or requirements assessment.")
    for steps in (360, 720, 1440):
        result = solve_mission(model, case, orbit.period / steps, table)
        battery = result.T[:, model.index("battery")]
        stack = result.T[:, model.index("stack")]
        peak = int(np.argmax(stack))
        print(
            f"P/{steps} max step: battery {battery.min():.5f} to {battery.max():.5f} K, "
            f"stack peak {stack[peak]:.5f} K at {result.t[peak]:.3f} s"
        )
    print("First orbit: start [s], mode, eclipse, stack [W], battery [W], draw [W]")
    for span in result.spans:
        if span.cycle == 0:
            mode = span.mode
            print(
                f"{mode.start_s:9.3f}",
                mode.name,
                span.eclipse,
                mode.heat_w["stack"],
                mode.heat_w["battery"],
                mode.electrical_w,
            )
    print(f"Two orbits: internal heat {sum(result.internal_j.values()):.3f} J")
    if result.electrical_wh is not None:
        print(f"Two orbits: electrical draw {result.electrical_wh:.6f} Wh")


if __name__ == "__main__":
    main()
