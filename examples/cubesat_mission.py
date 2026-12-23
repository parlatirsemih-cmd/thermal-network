"""Illustrative 3U startup with a switched stack and battery, then a periodic orbit.

Run from the checkout with python examples/cubesat_mission.py.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from cubesat_3u import NODES, build, case_table, unit_tables
from cubesat_3u_data import value

from thermal_network import (
    CircularOrbit,
    Environment,
    MissionCase,
    MissionMode,
    heat_flows,
    periodic_error,
    solve_mission,
    solve_periodic,
)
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


def mean_draw(case: MissionCase) -> float:
    """Orbit-average electrical draw [W], which the cells have to deliver."""
    ends = [*(m.start_s for m in case.modes[1:]), case.period_s]
    return (
        sum(
            (m.electrical_w or 0.0) * (end - m.start_s)
            for m, end in zip(case.modes, ends, strict=True)
        )
        / case.period_s
    )


def main() -> None:
    orbit = CircularOrbit(value("altitude"), 0.0)
    a, olr = MEANS[inclination_band(value("inclination"))]
    env = Environment(SOLAR_MEAN, olr, a, source_altitude=SOURCE_ALTITUDE, sza_correction=True)
    model = build(dict.fromkeys(NODES, 280.0))
    case = scenario(orbit)
    table = case_table(unit_tables(orbit), env, load_w=mean_draw(case))
    print("3U startup, beta = 0 deg, T0 = 280 K, illustrative inputs only.")
    print("Two orbits from a uniform start. No requirements assessment.")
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

    print("\nRepeat until the last orbit starts within 0.01 K of the periodic state (P/360):")
    repeats, distance = 1, float("inf")
    while distance > 0.01:
        repeats *= 2
        if repeats > 64:
            raise RuntimeError("no periodic state within 64 orbits")
        result = solve_mission(model, replace(case, repeats=repeats), orbit.period / 360, table)
        errors = periodic_error(model, result)
        worst = max(errors, key=lambda name: abs(errors[name]))
        distance = abs(errors[worst])
        first = next(s.first for s in result.spans if s.cycle == repeats - 1)
        i = model.index(worst)
        change = result.T[-1, i] - result.T[first, i]
        print(
            f"{repeats:2d} orbits: {worst} {errors[worst]:+.4f} K from periodic, "
            f"changed {change:+.4f} K over the last orbit"
        )
    periodic = solve_periodic(model, case, orbit.period / 360, table)
    difference = float(np.abs(periodic.T - result.T[-len(periodic.t) :]).max())
    print(f"solve_periodic gives the same orbit within {difference:.4f} K.")
    flows = heat_flows(model, result, table)
    print("Heat into each node over the last orbit [J]")
    print("node      internal  external  conduction  radiation    stored")
    for name, q in flows.nodes.items():
        parts = (q.internal_j, q.external_j, q.conduction_j, q.radiation_j, q.stored_j)
        a, b, c, d, e = (round(x, 1) + 0.0 for x in parts)  # + 0.0 turns -0.0 into 0.0
        print(f"{name:8s} {a:9.1f} {b:9.1f} {c:11.1f} {d:10.1f} {e:9.1f}")
    print(f"space absorbs {flows.boundary_j['space']:.1f} J")


if __name__ == "__main__":
    main()
