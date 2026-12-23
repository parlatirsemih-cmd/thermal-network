"""Design study of the 3U CubeSat: coatings, mounts, panels and heaters (D-047).

    python examples/cubesat_design.py [--cases]   (about six minutes)

1. One change at a time from the baseline.
2. The same changes added up to the selected design.
3. Heaters of the selected design: demand, size and faults.
4. The selected design against every limit.

Parts 1 and 2 use the two orbits that set the operating envelope, without an
uncertainty allowance. --cases runs the selected design through the whole case list
of cubesat_cases.py instead (about twenty minutes). It gives the orbits of part 4.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import cubesat_boards as boards
import cubesat_cases as cases
import cubesat_requirements as limits
import cubesat_uncertainty as study
import numpy as np
from cubesat_3u import END, LONG

from thermal_network import Cutoff, Heater

HOT, TRANSMIT, COLD, HOT_SURVIVAL, SURVIVAL = cases.MODES
ZERO_C = 273.15
BAND = 3.0  # K, between the switching temperatures of a thermostat
ON_BELOW = {"battery": 2.0, "payload": -8.0, "transceiver": -18.0}  # degC, limits + 2 K
MAX_DUTY = 0.70  # GSFC-STD-1000 (Gold Rules), heater-controlled elements


def heater(node: str, power_w: float) -> Heater:
    """Thermostat on its own node with a cutoff just above the band.

    Close to the band the cutoff also limits the energy that a stuck heater takes.
    """
    on = ON_BELOW[node] + ZERO_C
    off = on + BAND
    return Heater(f"{node} heater", node, node, power_w, on, off, 60.0,
                  cutoff=Cutoff(node, off + 3.0, off + 1.0))  # fmt: skip


BASELINE = boards.BASELINE
ENDS = replace(BASELINE, name="+ hard anodized ends", end="hard")
PANELS = replace(ENDS, name="+ 75 % cells, rest silver Teflon", cells=0.75, rest="teflon")
PAYLOAD = replace(PANELS, name="+ payload in foil, mount 0.1 W/K", payload_foil=True, G_payload=0.1)
# 2 W/K per long edge, about eight screws of 0.26 W/K (AFRL Table 3.22)
STIFF = replace(PAYLOAD, name="+ 4 mm panels, edge contacts x 4", t_long=4e-3, edge_joints=4.0)
SELECTED = replace(
    STIFF,
    name="selected",
    heaters=(
        heater("battery", 2.5),
        heater("payload", 2.5),
        heater("transceiver", 0.5),
    ),
)

SINGLE = (
    BASELINE,
    replace(BASELINE, name="55 % cells, rest white paint", cells=0.55),
    replace(BASELINE, name="75 % cells, rest silver Teflon", cells=0.75, rest="teflon"),
    replace(BASELINE, name="hard anodized ends", end="hard"),
    replace(BASELINE, name="bright interior", inner="bright"),
    replace(BASELINE, name="battery in foil", battery_foil=True),
    replace(BASELINE, name="payload in foil, mount 0.1 W/K", payload_foil=True, G_payload=0.1),
    replace(BASELINE, name="transceiver strap 0.3 W/K", G_strap=0.3),
    replace(BASELINE, name="edge contacts x 4", edge_joints=4.0),
    replace(BASELINE, name="4 mm panels", t_long=4e-3),
)
STEPS = (BASELINE, ENDS, PANELS, PAYLOAD, STIFF)

HOTTEST = ("nadir", "hot_olr", 70.218)
COLDEST = ("nadir", "cold_olr", 0.0)


def survival(averaging: float) -> tuple[study.Orbit, ...]:
    """Hottest orbit, coldest with enough power for the heaters, coldest of all."""
    cold = limits.survival(averaging, 43.125)
    return (*cold, (SURVIVAL, "nadir", (averaging, "cold_olr", 0.0)))


SETTING: limits.Setting = {
    # from the envelopes of the selected design, --cases
    "battery": limits.operating(1800.0, "cold_olr") + survival(1800.0),
    "payload": limits.operating(1800.0, "cold_olr") + survival(1800.0),
    "obc": limits.operating(128.0, "cold_combined"),
    "transceiver": limits.operating(128.0, "cold_combined"),
    "magnetorquer": limits.operating(128.0, "cold_combined"),
    "long faces": limits.operating(128.0, "cold_olr"),
    "end faces": limits.operating(16.0, "cold_olr"),
}


def nominal(design: boards.Design) -> study.Values:
    return {name: p.nominal for name, p in study.inputs_of(design).items()}


def extremes(design: boards.Design, steps: int = 180) -> dict[str, tuple[float, float]]:
    """Hottest and coldest value [degC] of every node without heaters."""
    averaging = cases.averaging_times(design)
    found: dict[tuple[str, float], study.Values] = {}
    out = {}
    for node, t in averaging.items():
        for mode in (HOT, TRANSMIT, COLD):
            attitude, environment, beta = HOTTEST if mode.hot else COLDEST
            if (mode.name, t) not in found:
                orbit = (mode, attitude, (t, environment, beta))
                evaluate = study.response(orbit, steps=steps, design=design)
                found[mode.name, t] = evaluate(nominal(design))
        hot = max(found[m.name, t][f"{node}_max_K"] for m in (HOT, TRANSMIT))
        out[node] = (hot - ZERO_C, found[COLD.name, t][f"{node}_min_K"] - ZERO_C)
    return out


def demand(
    design: boards.Design,
    x: study.Values | None = None,
    steps: int = 120,
    environment: str = COLDEST[1],
    averaging: float = 1800.0,
) -> dict[str, float]:
    """Constant heat [W] that keeps the units of ON_BELOW at their switch-on temperature.

    Newton iteration on all units that need heat at once. The cells deliver this
    heat as well. Where they cannot, the result is what would be needed.
    """
    orbit = (COLD, COLDEST[0], (averaging, environment, COLDEST[2]))
    x = x or nominal(design)
    nodes = list(ON_BELOW)
    target = np.array([ON_BELOW[n] + ZERO_C for n in nodes])

    def coldest(heat: np.ndarray) -> np.ndarray:
        given = dict(zip(nodes, heat.tolist(), strict=True))
        y = study.response(orbit, steps=steps, design=design, heat=given)(x)
        return np.array([y[f"{n}_min_K"] for n in nodes])

    heat = np.zeros(len(nodes))
    T = coldest(heat)
    slope = np.column_stack([(coldest(0.3 * unit) - T) / 0.3 for unit in np.eye(len(nodes))])
    for _ in range(20):
        if np.all((np.abs(target - T) < 0.02) | ((heat == 0) & (T > target))):
            return dict(zip(nodes, heat.tolist(), strict=True))
        active = np.flatnonzero((heat > 0) | (T < target))
        change = np.linalg.solve(slope[np.ix_(active, active)], (target - T)[active])
        heat[active] = np.maximum(heat[active] + change, 0.0)
        T = coldest(heat)
    raise RuntimeError(f"no heater power found for {design.name}")


def power_left(design: boards.Design) -> tuple[float, str]:
    """Orbit-average output of the cells minus the load and the heat demand [W], in the
    cold environment that leaves least. Little albedo costs power, not temperature."""
    found = []
    for environment in COLD.cases:
        key = (cases.ORBIT_AVERAGE, environment, COLDEST[2])
        heat = sum(demand(design, environment=environment).values())
        output = cases.cell_output(COLDEST[0], key, design)
        found.append((float(output - COLD.load_w - heat), environment))
    return min(found)


def table(designs: tuple[boards.Design, ...]) -> None:
    print("| Design | battery | payload | transceiver | long faces, cold | end faces, cold "
          "| heat for battery + payload + transceiver [W] | power left [W] |")  # fmt: skip
    print("|---" * 8 + "|")
    for design in designs:
        T = extremes(design)
        heat = demand(design)
        pairs = [f"{T[n][0]:.1f} / {T[n][1]:.1f}" for n in ("battery", "payload", "transceiver")]
        cold = [f"{min(T[f][1] for f in faces):.1f}" for faces in (LONG, END)]
        need = " + ".join(f"{heat[n]:.2f}" for n in ON_BELOW)
        print(f"| {design.name} | {' | '.join(pairs + cold)} | {need} "
              f"| {power_left(design)[0]:+.2f} |", flush=True)  # fmt: skip


def demand_shifts(design: boards.Design) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    """Change of the demand [W] of every heater and of their total with one input at the
    low and at the high end of its range."""
    centre = demand(design)

    def change(name: str, x: float) -> dict[str, float]:
        need = demand(design, nominal(design) | {name: x})
        out = {n: need[n] - centre[n] for n in centre}
        return out | {"total": sum(out.values())}

    return {
        name: (change(name, p.nominal - p.half_width), change(name, p.nominal + p.half_width))
        for name, p in study.inputs_of(design).items()
    }


def sizing(design: boards.Design) -> None:
    need, shifts = demand(design), demand_shifts(design)
    spread = {n: study.combined(shifts, n) for n in (*ON_BELOW, "total")}
    print("| Heater | Demand [W] | Range [W] | Installed [W] | Duty | Duty with the range |")
    print("|---" * 6 + "|")
    for h in design.heaters:
        d, r = need[h.node], spread[h.node]
        print(f"| {h.node} | {d:.2f} | {r:.2f} | {h.power_w:.1f} | {d / h.power_w:.2f} "
              f"| {(d + r) / h.power_w:.2f} |")  # fmt: skip
    left, environment = power_left(design)
    size = {name: max(abs(c["total"]) for c in both) for name, both in shifts.items()}
    largest = max(size, key=lambda name: size[name])
    print(f"\nDuty limit {MAX_DUTY:.2f}. Total demand {sum(need.values()):.2f} W, range "
          f"{spread['total']:.2f} W. The cells have {left:.2f} W left ({environment}), "
          f"{left - spread['total']:+.2f} W with the range.\n"
          f"Largest input: {largest}, {size[largest]:.2f} W.")  # fmt: skip


def faults(design: boards.Design, steps: int = 360) -> None:
    """One fault at a time, in the hottest and in the coldest operating orbit."""
    variants: dict[str, tuple[Heater, ...]] = {"no fault": design.heaters}
    for i, h in enumerate(design.heaters[:2]):
        for label, change in (
            ("off", replace(h, fault="off")),
            ("on, without cutoff", replace(h, fault="on", cutoff=None)),
            ("on, with cutoff", replace(h, fault="on")),
        ):
            others = list(design.heaters)
            others[i] = change
            variants[f"{h.node} stuck {label}"] = tuple(others)
    print("| Orbit | Heaters | " + " | ".join(f"{n} [degC]" for n in ON_BELOW)
          + " | average power [W] |")  # fmt: skip
    print("|---" * 6 + "|")
    for mode, (attitude, environment, beta) in ((HOT, HOTTEST), (COLD, COLDEST)):
        for name, heaters in variants.items():
            orbit = (mode, attitude, (1800.0, environment, beta))
            found = limits.simulate(orbit, replace(design, heaters=heaters), steps)
            if found is None:
                print(f"| {mode.name} | {name} | the cells cannot deliver this | | | |")
                continue
            model, run, _, draw = found
            first = next(s.first for s in run.spans if s.cycle == limits.STARTUP)
            T = {n: run.T[first:, model.index(n)] - ZERO_C for n in ON_BELOW}
            span = [f"{T[n].min():.1f} to {T[n].max():.1f}" for n in ON_BELOW]
            power = " + ".join(f"{draw[h.name]:.2f}" for h in heaters)
            print(f"| {mode.name} | {name} | {' | '.join(span)} | {power} |", flush=True)


def main() -> None:
    for title, designs in (("One change at a time", SINGLE), ("Added up", STEPS)):
        print(f"\n## {title}, hottest / coldest value [degC], heaters off\n")
        table(designs)
    print("\n## Heaters of the selected design\n")
    sizing(SELECTED)
    print("\n## Heater faults\n")
    faults(SELECTED)
    print("\n## Selected design against the limits\n")
    limits.report(SETTING, SELECTED)
    print("\nThe lower limits of units with a heater have no allowance in kelvin. They hold"
          "\nwhile the cells can deliver the demand and its range given above.")  # fmt: skip
    mode, attitude, key = survival(1800.0)[1]
    output = cases.cell_output(attitude, (cases.ORBIT_AVERAGE, *key[1:]), SELECTED)
    print(f"\n{mode.name}, {attitude}, {key[1]}, beta = {key[2]:g} deg: the cells deliver "
          f"{output:.2f} W, the load without heaters is {mode.load_w:.2f} W.")  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--cases", action="store_true", help="run the whole case list instead")
    if parser.parse_args().cases:
        cases.main(design=SELECTED)
    else:
        main()
