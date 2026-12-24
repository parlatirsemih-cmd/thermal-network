"""Design study of the 3U CubeSat: cells, coatings, mounts, panels, heaters (D-047, D-053).

    python examples/cubesat_design.py [--cases | --options]   (about eight minutes)

1. One change at a time from the baseline.
2. The same changes added up to the selected design.
3. Heaters of the selected design: demand, size and faults. Power left for them.
4. The selected design against every limit.
5. How long the battery bridges an end at the Sun.

Parts 1 and 2 use the two orbits that set the operating envelope, without an
uncertainty allowance. --cases runs the selected design through the whole case list
of cubesat_cases.py instead (about fifteen minutes). It gives the orbits of part 4.
--options compares the layouts that were considered (D-053, about five minutes).
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import cubesat_3u as cube
import cubesat_boards as boards
import cubesat_cases as cases
import cubesat_requirements as limits
import cubesat_uncertainty as study
import numpy as np
from cubesat_3u import END, LONG
from cubesat_3u_data import value

from thermal_network import Cutoff, Heater, sso_beta_deg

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


CELLS = boards.share(7, "+y")  # panel of a 3U
END_CELLS = boards.share(2, "+x")  # panel of a 1U
STANDOFF = 10e-3  # m

BASELINE = boards.BASELINE
ENDS = replace(BASELINE, name="+ hard anodized ends", end="hard")
PANELS = replace(
    ENDS, name="+ 7 cells per long face, rest silver Teflon", cells=CELLS, rest="teflon2"
)
POWER = replace(PANELS, name="+ 2 cells per end", end_cells=END_CELLS)
PAYLOAD = replace(
    POWER, name="+ payload in foil, on standoffs", payload_foil=True, standoff=STANDOFF
)
# 2 W/K per long edge, about eight screws of 0.26 W/K (AFRL Table 3.22)
STIFF = replace(PAYLOAD, name="+ 4 mm panels, edge contacts x 4", t_long=4e-3, edge_joints=4.0)
RULE = replace(STIFF, name="+ payload on for half of the time above 65 deg", payload_duty=0.5)
SELECTED = replace(
    RULE,
    name="selected",
    heaters=(
        heater("battery", 2.5),
        heater("payload", 2.5),
        heater("transceiver", 0.5),
    ),
)

SINGLE = (
    BASELINE,
    replace(BASELINE, name="6 cells per long face, rest white paint", cells=boards.share(6, "+y")),
    replace(
        BASELINE, name="7 cells per long face, rest silver Teflon", cells=CELLS, rest="teflon2"
    ),
    replace(BASELINE, name="2 cells per end", end_cells=END_CELLS),
    replace(BASELINE, name="hard anodized ends", end="hard"),
    replace(BASELINE, name="bright interior", inner="bright"),
    replace(BASELINE, name="battery in foil", battery_foil=True),
    replace(BASELINE, name="payload in foil, on standoffs", payload_foil=True, standoff=STANDOFF),
    replace(BASELINE, name="transceiver strap 0.3 W/K", G_strap=0.3),
    replace(BASELINE, name="edge contacts x 4", edge_joints=4.0),
    replace(BASELINE, name="4 mm panels", t_long=4e-3),
)
STEPS = (BASELINE, ENDS, PANELS, POWER, PAYLOAD, STIFF, RULE)

HOTTEST = ("nadir", "hot_olr", 70.218)
COLDEST = ("nadir", "cold_olr", 0.0)


def cold_orbit(environment: str = COLDEST[1], averaging: float = 1800.0) -> study.Orbit:
    """Coldest operating orbit for the units with a heater."""
    return (COLD, COLDEST[0], (averaging, environment, COLDEST[2]))


SETTING: limits.Setting = {
    # from the envelopes of the selected design, --cases
    "battery": limits.operating(896.0, 1800.0, "cold_olr")
    + limits.survival(896.0, 1800.0, "cold_olr"),
    "payload": limits.operating(896.0, 1800.0, "cold_olr", boards.HIGH_BETA)
    + limits.survival(896.0, 1800.0, "cold_olr"),
    "converter": limits.operating(128.0, 128.0, "cold_combined"),
    "obc": limits.operating(128.0, 128.0, "cold_combined"),
    "transceiver": limits.operating(128.0, 128.0, "cold_combined"),
    "magnetorquer": limits.operating(16.0, 16.0, "cold_combined"),
    "long faces": limits.operating(128.0, 128.0, "cold_olr"),
    "end faces": limits.operating(16.0, 16.0, "cold_olr"),
}


FOUR = boards.share(4, "+y")  # two panels of a 1U
OPTIONS = (
    # mount of 0.1 W/K as in D-052, of which the rods are 0.15 W/K
    replace(STIFF, name="D-052: 75 % cells, 5 mil", cells=0.75, rest="teflon", end_cells=0.0,
            standoff=boards.standoffs(1.0) / 0.15),
    replace(STIFF, name="7 cells per long face, 5 mil, rods of 8 mm", rest="teflon", standoff=8e-3),
    replace(STIFF, name="the same with 2 mil"),
    replace(SELECTED, heaters=()),
    replace(STIFF, name="4 cells on +y and -y, rods of 14 mm", side_cells=FOUR, standoff=14e-3),
)  # fmt: skip


def nominal(design: boards.Design) -> study.Values:
    return {name: p.nominal for name, p in study.inputs_of(design).items()}


def extremes(design: boards.Design, steps: int = 180) -> dict[str, tuple[float, float]]:
    """Hottest and coldest value [degC] of every node without heaters."""
    averaging = cases.averaging_times(design)
    orbits = [(HOT, *HOTTEST), (TRANSMIT, *HOTTEST), (COLD, *COLDEST)]
    if design.payload_duty < 1:  # last orbit with the payload on all the time
        orbits.append((HOT, *HOTTEST[:2], boards.HIGH_BETA))
    hot: dict[float, list[study.Values]] = {}
    cold: dict[float, list[study.Values]] = {}
    for mode, attitude, environment, beta in orbits:
        for t in {t for times in averaging.values() for t in times}:
            orbit = (mode, attitude, (t, environment, beta))
            evaluate = study.response(orbit, steps=steps, design=design)
            (hot if mode.hot else cold).setdefault(t, []).append(evaluate(nominal(design)))
    return {
        node: (
            max(y[f"{node}_max_K"] for t in times for y in hot[t]) - ZERO_C,
            min(y[f"{node}_min_K"] for t in times for y in cold[t]) - ZERO_C,
        )
        for node, times in averaging.items()
    }


def demand(
    design: boards.Design,
    x: study.Values | None = None,
    steps: int = 120,
    orbit: study.Orbit | None = None,
) -> dict[str, float]:
    """Constant heat [W] that keeps the units of ON_BELOW at their switch-on temperature.

    Newton iteration on all units that need heat at once. The cells deliver this
    heat as well. Where they cannot, the result is what would be needed.
    """
    x = x or nominal(design)
    nodes = list(ON_BELOW)
    target = np.array([ON_BELOW[n] + ZERO_C for n in nodes])

    def coldest(heat: np.ndarray) -> np.ndarray:
        given = dict(zip(nodes, heat.tolist(), strict=True))
        y = study.response(orbit or cold_orbit(), steps=steps, design=design, heat=given)(x)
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


def draw(
    design: boards.Design, x: study.Values | None = None, orbit: study.Orbit | None = None
) -> float:
    """Electricity [W] that loads, heaters and losses take from the cells."""
    x, orbit = x or nominal(design), orbit or cold_orbit()
    return sum(study.power(orbit, design, x, demand(design, x, orbit=orbit)).values())


def power_left(design: boards.Design) -> tuple[float, str]:
    """Orbit-average output of the cells minus what is drawn from them [W], in the
    cold environment that leaves least. Little albedo costs power, not temperature."""
    found = []
    for environment in COLD.cases:
        output = cases.cell_output(
            COLDEST[0], (cases.ORBIT_AVERAGE, environment, COLDEST[2]), design
        )
        found.append((output - draw(design, orbit=cold_orbit(environment)), environment))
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


def shifts(
    design: boards.Design, environment: str
) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    """Change [W] of the demand of every heater and of the draw from the cells with one
    input at the low and at the high end of its range."""
    orbit = cold_orbit(environment)

    def values(x: study.Values) -> dict[str, float]:
        need = demand(design, x, orbit=orbit)
        return need | {"draw": sum(study.power(orbit, design, x, need).values())}

    centre = values(nominal(design))

    def change(name: str, x: float) -> dict[str, float]:
        moved = values(nominal(design) | {name: x})
        return {n: moved[n] - centre[n] for n in centre}

    return {
        name: (change(name, p.nominal - p.half_width), change(name, p.nominal + p.half_width))
        for name, p in study.inputs_of(design).items()
    }


def sizing(design: boards.Design) -> None:
    """Heaters in the coldest environment, power in the one that leaves least."""
    need, moved = demand(design), shifts(design, COLDEST[1])
    print("| Heater | Demand [W] | Range [W] | Installed [W] | Duty | Duty with the range |")
    print("|---" * 6 + "|")
    for h in design.heaters:
        d, r = need[h.node], study.combined(moved, h.node)
        print(f"| {h.node} | {d:.2f} | {r:.2f} | {h.power_w:.1f} | {d / h.power_w:.2f} "
              f"| {(d + r) / h.power_w:.2f} |")  # fmt: skip
    left, environment = power_left(design)
    moved = shifts(design, environment)
    spread = study.combined(moved, "draw")
    size = {name: max(abs(c["draw"]) for c in both) for name, both in moved.items()}
    largest = sorted(size, key=lambda name: -size[name])[:3]
    print(f"\nDuty limit {MAX_DUTY:.2f}. The cells have {left:.2f} W left ({environment}). The "
          f"input ranges move the draw by {spread:.2f} W, which leaves {left - spread:+.2f} W.\n"
          f"Largest inputs: {', '.join(f'{n} {size[n]:.2f} W' for n in largest)}.")  # fmt: skip


def end_to_sun(design: boards.Design) -> list[tuple[str, float, float, str, float]]:
    """How long a full battery bridges what the cells do not deliver with an end at the Sun.

    For both ends: missing power [W], time [h], environment and beta, survival mode with
    the heaters on, the worst of all cold environments and beta angles.
    """
    out = []
    for end in ("+x end to Sun", "-x end to Sun"):
        found = []
        for environment in SURVIVAL.cases:
            for beta in (b for b in cube.betas(quick=False) if b >= 0):
                output = cases.cell_output(end, (cases.ORBIT_AVERAGE, environment, beta), design)
                orbit = (SURVIVAL, end, (1800.0, environment, beta))
                found.append((draw(design, orbit=orbit) - output, environment, beta))
        missing, environment, beta = max(found)
        out.append((end, missing, value("battery_energy") / missing, environment, beta))
    return out


def margins(design: boards.Design) -> dict[str, tuple[float, float]]:
    """Margin and uncertainty allowance [K] of the limits that decide between the options,
    in the hottest and coldest orbits of either attitude. Last the power [W]."""
    high = [
        (a, (896.0, "hot_olr", b)) for a, b in (HOTTEST[::2], ("long face to Sun", -HOTTEST[2]))
    ]
    warm = [(mode, *o) for mode in (HOT, TRANSMIT) for o in high]
    warm.append((HOT, "nadir", (896.0, "hot_olr", boards.HIGH_BETA)))
    short = [(TRANSMIT, a, (128.0, *key[1:])) for a, key in high]
    cold = [cold_orbit(name, 16.0) for name in COLD.cases]
    x, inputs, heat = nominal(design), study.inputs_of(design), demand(design)

    def worst(orbits: list[study.Orbit], node: str, limit: float) -> tuple[float, float]:
        found = []
        for orbit in orbits:
            side, sign = ("max", 1.0) if orbit[0].hot else ("min", -1.0)
            given = {} if orbit[0].hot else heat
            evaluate = study.response(orbit, steps=90, design=design, heat=given)
            y = evaluate(x)
            key = f"{node}_{side}_K"
            allowance = study.combined(study.range_shifts(evaluate, y, inputs), key)
            found.append((sign * (limit + ZERO_C - y[key]), allowance))
        return min(found, key=lambda pair: pair[0] - pair[1])

    def coldest(faces: tuple[str, ...], limit: float) -> tuple[float, float]:
        return min((worst(cold, f, limit) for f in faces), key=lambda pair: pair[0] - pair[1])

    left, environment = power_left(design)
    return {
        "battery": worst(warm, "battery", value("limit_battery_max")),
        "payload": worst(warm, "payload", value("limit_payload_max")),
        "transceiver": worst(short, "transceiver", value("limit_transceiver_max")),
        "long faces": coldest(LONG, value("limit_long_face")),
        "end faces": coldest(END, value("limit_end_face")),
        "power": (left, study.combined(shifts(design, environment), "draw")),
    }


def options() -> None:
    """What is left after the uncertainty allowance [K], and of the power [W]."""
    names = ["battery, hot", "payload, hot", "transceiver, hot", "long faces, cold", "ends, cold"]
    print("| Option | " + " | ".join([*names, "power [W]"]) + " |")
    print("|---" * 7 + "|")
    for design in OPTIONS:
        found = [margin - allowance for margin, allowance in margins(design).values()]
        cells = [f"{x:+.1f}" for x in found[:-1]] + [f"{found[-1]:+.2f}"]
        print(f"| {design.name} | {' | '.join(cells)} |", flush=True)


def time_above(beta: float) -> float:
    """Share of the time with a larger angle between orbit plane and Sun, over many years."""
    middle = (np.arange(360) + 0.5) / 360
    angles = [
        sso_beta_deg(value("inclination"), 24.0 * node, 360.0 * sun)
        for node in middle
        for sun in middle
    ]
    return float(np.mean(np.abs(angles) > beta))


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
            orbit = (mode, attitude, (896.0 if mode.hot else 1800.0, environment, beta))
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
    share = time_above(boards.HIGH_BETA)
    print(f"\nThe rule for the payload applies above |beta| = {boards.HIGH_BETA:g} deg, "
          f"{100 * share:.1f} % of the time or {365 * share:.0f} days per year.")  # fmt: skip
    print("\n## An end at the Sun in survival mode, heaters on\n")
    for end, missing, hours, environment, beta in end_to_sun(SELECTED):
        print(
            f"{end}: {missing:.2f} W are missing ({environment}, beta = {beta:g} deg). "
            f"A full battery of {value('battery_energy'):.0f} Wh lasts {hours:.0f} h."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--cases", action="store_true", help="run the whole case list instead")
    parser.add_argument("--options", action="store_true", help="compare cell layouts instead")
    args = parser.parse_args()
    if args.cases:
        cases.main(design=SELECTED)
    elif args.options:
        options()
    else:
        main()
