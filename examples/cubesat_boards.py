"""The 3U network with the electronics stack as four units (D-044).

From -x to +x: payload, battery, on-board computer, transceiver, magnetorquer
board. Everything else is the network of cubesat_3u.py. The mass of the stack and
its mounts to the end faces are unchanged, so the difference between the two
networks comes from the split alone.

Neighbouring units exchange heat through spacers and connector and by radiation
between their facing sides. The battery sits between payload and computer. Half
of its mount and half of its surface go to each of them, and the spacers of the
gap pass by it.

    python examples/cubesat_boards.py   (half a minute)

compares the two networks in one orbit per power mode and varies the conductance
between the units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import cubesat_3u as cube
from cubesat_3u_data import value
from cubesat_interior import interior

from thermal_network import CircularOrbit, Model, design_environments

UNITS = ("payload", "obc", "transceiver", "magnetorquer")
NODES = (*cube.FACES, *UNITS, "battery")


@dataclass(frozen=True)
class Inputs(cube.ThermalInputs):
    """Inputs of the network, plus the conductance of one gap between units [W/K]."""

    G_boards: float = value("G_boards")

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (math.isfinite(self.G_boards) and self.G_boards > 0):
            raise ValueError("G_boards must be positive and finite")


DEFAULTS = Inputs()


def board_exchange_area() -> float:
    """Two facing boards with a narrow gap: grey parallel plates [m^2]."""
    return value("board_side") ** 2 / (2.0 / value("board_eps") - 1.0)


def conductors(params: Inputs = DEFAULTS) -> list[tuple[str, str, float]]:
    before, after = UNITS[:2]  # neighbours of the battery
    links = [link for link in cube.conductors(params) if "stack" not in link]
    links += [("-x", UNITS[0], params.G_mount), ("+x", UNITS[-1], params.G_mount)]
    links += [(a, b, params.G_boards) for a, b in zip(UNITS, UNITS[1:], strict=False)]
    return links + [("battery", unit, params.G_battery / 2) for unit in (before, after)]


def radiation(params: Inputs = DEFAULTS, *, seed: int = 2026) -> list[tuple[str, str, float]]:
    """Enclosure of panels and split stack, then the gaps inside the stack."""
    units = tuple((unit, value(f"{unit}_length")) for unit in UNITS)
    links = list(interior(seed=seed, eps=params.inner_eps, units=units).links)
    links += [("battery", unit, params.R_battery / 2) for unit in UNITS[:2]]
    # The battery blocks the view between the first two units.
    return links + [
        (a, b, board_exchange_area()) for a, b in zip(UNITS[1:], UNITS[2:], strict=False)
    ]


def capacitances(params: Inputs = DEFAULTS) -> dict[str, float]:
    """The heat capacity of the stack in the proportions of the units' masses."""
    C = cube.capacitances(params)
    stack = C.pop("stack")
    total = sum(value(f"{unit}_mass") for unit in UNITS)
    return C | {unit: stack * value(f"{unit}_mass") / total for unit in UNITS}


def build(
    T0: dict[str, float],
    extra_q: dict[str, float] | None = None,
    *,
    power: dict[str, float],
    params: Inputs = DEFAULTS,
    ray_seed: int = 2026,
) -> Model:
    extra_q = extra_q or {}
    C = capacitances(params)
    m = Model()
    for name in NODES:
        m.add_node(name, C[name], T0[name], power.get(name, 0.0) + extra_q.get(name, 0.0))
    m.add_boundary("space", cube.SPACE_T)
    for a, b, G in conductors(params):
        m.add_conductor(a, b, G)
    for a, b, R in radiation(params, seed=ray_seed):
        m.add_radiative_link(a, b, R)
    for surface in cube.outer_surfaces(params):
        surface.add_to(m)
    return m


def _row(run: cube.Run, columns: list[int], hot: bool) -> str:
    T = run.T[:, columns] - 273.15
    return " | ".join(f"{x:.1f}" for x in (T.max(axis=0) if hot else T.min(axis=0)))


def main() -> None:
    import cubesat_cases as cases  # it imports this module

    orbits = {
        "hot operating": ("long edge to Sun", (1800.0, "hot_olr", 70.218)),
        "hot transmit": ("long edge to Sun", (1800.0, "hot_olr", 70.218)),
        "cold operating": ("nadir", (1800.0, "cold_olr", 0.0)),
        "survival": ("+x end to Sun", (1800.0, "cold_olr", 56.0)),
    }
    print("Extreme temperatures [degC], 1800 s environments. G: W/K between two units.\n")
    print("| Mode | G | " + " | ".join((*UNITS, "battery")) + " |")
    print("|---" * (len(UNITS) + 3) + "|")
    for mode in cases.MODES:
        attitude, (averaging, environment, beta) = orbits[mode.name]
        env = design_environments(value("inclination"), averaging)[environment]
        table = cube.case_table(cases.units(attitude, beta), env, load_w=mode.load_w)
        period = CircularOrbit(value("altitude"), beta).period
        total = {"stack": mode.load_w - mode.power["battery"], "battery": mode.power["battery"]}
        one = cube.periodic_run(table, period, 180, builder=partial(cube.build, power=total))
        print(f"| {mode.name} | one node | {_row(one, [6] * len(UNITS) + [7], mode.hot)} |")
        for G in (0.01, value("G_boards"), 0.1, 0.2):
            builder = partial(build, power=mode.power, params=Inputs(G_boards=G))
            run = cube.periodic_run(table, period, 180, nodes=NODES, builder=builder)
            print(f"| {mode.name} | {G:g} | {_row(run, list(range(6, len(NODES))), mode.hot)} |")


if __name__ == "__main__":
    main()
