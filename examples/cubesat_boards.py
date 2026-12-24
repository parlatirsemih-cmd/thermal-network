"""The 3U network with the electronics stack as five units (D-044, D-053).

From -x to +x: payload, battery, power board, on-board computer, transceiver,
magnetorquer board. Everything else is the network of cubesat_3u.py. The mass of the
stack and its mounts to the end faces are unchanged, so the difference between the
two networks comes from the split alone.

Neighbouring units exchange heat through spacers and connector and by radiation
between their facing sides. The battery sits between payload and power board. Half
of its mount and half of its surface go to each of them, and the spacers of the
gap pass by it.

Converters and wires lose a part of the electricity on its way from the cells to the
loads. The cells have to deliver it as well, and it becomes heat on the power board
(``with_losses``).

    python examples/cubesat_boards.py   (half a minute)

compares the two networks in one orbit per power mode and varies the conductance
between the units.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

import cubesat_3u as cube
from cubesat_3u_data import value
from cubesat_interior import interior

from thermal_network import CircularOrbit, Environment, Heater, Model, design_environments

UNITS = ("payload", "converter", "obc", "transceiver", "magnetorquer")
NODES = (*cube.FACES, *UNITS, "battery")
HIGH_BETA = 65.0  # deg, above it a design can run its payload for a part of the time (D-053)


@dataclass(frozen=True)
class Inputs(cube.ThermalInputs):
    """Inputs of the network. G_payload to G_strap are design changes (D-047)."""

    G_boards: float = value("G_boards")  # one gap between units [W/K]
    G_payload: float | None = None  # mount of the payload, None: G_mount [W/K]
    payload_eps: float | None = None  # sides of the payload, None: inner_eps
    G_strap: float = 0.0  # transceiver to the four long faces together [W/K]
    board_eps: float = value("board_eps")

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("G_boards", "G_payload"):
            G = getattr(self, name)
            if G is not None and not (math.isfinite(G) and G > 0):
                raise ValueError(f"{name} must be positive and finite")
        if not (math.isfinite(self.G_strap) and self.G_strap >= 0):
            raise ValueError("G_strap must be non-negative and finite")
        for eps in (self.payload_eps, self.board_eps):
            if eps is not None and not 0 < eps <= 1:
                raise ValueError("every emittance must be in (0, 1]")


DEFAULTS = Inputs()


def with_losses(
    loads: Mapping[str, float], efficiency: float = value("path_efficiency")
) -> dict[str, float]:
    """Heat [W] per node: the loads, and on the power board what is lost on the way to
    them. The sum is the electricity that the cells deliver on orbit average."""
    if not 0 < efficiency <= 1:
        raise ValueError("path efficiency must be in (0, 1]")
    lost = sum(loads.values()) * (1.0 / efficiency - 1.0)
    return dict(loads) | {"converter": loads.get("converter", 0.0) + lost}


def share(count: int, face: str) -> float:
    """Share of a face that this number of cells covers."""
    return count * value("cell_area") / cube.area(face)


def standoffs(length: float) -> float:
    """Four titanium rods side by side, without their contacts [W/K]."""
    area = math.pi / 4 * value("standoff_diameter") ** 2
    return 4 * value("ti_conductivity") * area / length


def board_exchange_area(eps: float = DEFAULTS.board_eps) -> float:
    """Two facing boards with a narrow gap: grey parallel plates [m^2]."""
    return value("board_side") ** 2 / (2.0 / eps - 1.0)


@dataclass(frozen=True)
class Design:
    """Choices of coating, mounting and heaters. The defaults are the baseline (D-047).

    Coatings are the first part of a name in cubesat_3u_data.py, for example
    "white" for white_alpha and white_eps.
    """

    name: str = "baseline"
    cells: float = 1.0  # share of the long faces covered with cells
    side_cells: float | None = None  # the same on +y and -y only, None: as the other two
    rest: str = "white"  # coating of the share without cells
    end_cells: float = 0.0  # share of the end faces covered with cells
    end: str = "end"  # coating of the end faces
    inner: str = "inner"  # coating of the interior
    battery_foil: bool = False
    payload_foil: bool = False
    standoff: float | None = None  # length of the standoffs under the payload [m]
    G_strap: float = 0.0  # transceiver to the long faces [W/K]
    edge_joints: float = 1.0  # factor on the contacts of all panel edges
    t_long: float = value("t_long_face")  # thickness of the long faces [m]
    payload_duty: float = 1.0  # share of the time that the payload runs above HIGH_BETA
    heaters: tuple[Heater, ...] = ()

    def inputs(self, x: Mapping[str, float] | None = None) -> Inputs:
        """Inputs of the network. x can replace the nominal optical values and
        carry factors on resistances, areas and capacities (cubesat_uncertainty.py)."""
        x = x or {}
        d = DEFAULTS

        def optical(name: str, coating: str) -> float:
            kind = name.split("_")[1]
            return x.get(name, value(f"{coating}_{kind}"))

        def face(kind: str, cells: float) -> float:
            bare = optical(f"rest_{kind}", self.rest) if cells < 1 else 0.0
            return cells * optical(f"cell_{kind}", "cell") + (1 - cells) * bare

        def end(kind: str) -> float:
            bare = optical(f"end_{kind}", self.end)
            if not self.end_cells:
                return bare
            return self.end_cells * optical(f"cell_{kind}", "cell") + (1 - self.end_cells) * bare

        foil = x.get("foil_eps", value("foil_eps"))
        board = x.get("board_eps", d.board_eps)
        R_battery = d.R_battery
        if self.battery_foil:  # pack and boards as grey parallel plates
            pair = 1.0 / (1.0 / foil + 1.0 / board - 1.0)
            R_battery *= pair / value("battery_eps_eff")
        mounts = x.get("stack_resistance", 1.0)
        payload = mounts / d.G_mount
        if self.standoff:  # in series with the contacts
            payload += x.get("standoff_resistance", 1.0) / standoffs(self.standoff)
        side = self.side_cells
        return Inputs(
            cell_alpha=face("alpha", self.cells),
            cell_eps=face("eps", self.cells),
            sides=None if side is None else (face("alpha", side), face("eps", side), side),
            end_alpha=end("alpha"),
            end_eps=end("eps"),
            inner_eps=optical("inner_eps", self.inner),
            edge_joints=self.edge_joints / x.get("edge_resistance", 1.0),
            G_mount=d.G_mount / mounts,
            G_payload=1.0 / payload,
            G_strap=self.G_strap / mounts,
            G_battery=d.G_battery / x.get("battery_resistance", 1.0),
            R_battery=R_battery * x.get("battery_view", 1.0),
            C_stack=d.C_stack * x.get("stack_capacity", 1.0),
            C_battery=d.C_battery * x.get("battery_capacity", 1.0),
            G_boards=x.get("board_conductance", d.G_boards),
            payload_eps=foil if self.payload_foil else None,
            t_long=self.t_long,
            board_eps=board,
            cells_long=self.cells,
            cells_end=self.end_cells,
        )

    def loads(self, loads: Mapping[str, float], beta: float) -> dict[str, float]:
        """Orbit-average electricity [W] per node, with the rule for the payload."""
        duty = self.payload_duty if abs(beta) > HIGH_BETA else 1.0
        return dict(loads) | {"payload": duty * loads.get("payload", 0.0)}

    def cell_output(self, u: cube.UnitTables, env: Environment) -> float:
        """Largest orbit-average electrical power of the cells [W]."""
        return cube.cell_output(u, env, self.inputs())


BASELINE = Design()


def conductors(params: Inputs = DEFAULTS) -> list[tuple[str, str, float]]:
    before, after = UNITS[:2]  # neighbours of the battery
    links = [link for link in cube.conductors(params) if "stack" not in link]
    payload = params.G_mount if params.G_payload is None else params.G_payload
    links += [("-x", UNITS[0], payload), ("+x", UNITS[-1], params.G_mount)]
    if params.G_strap:
        links += [("transceiver", face, params.G_strap / 4) for face in cube.LONG]
    links += [(a, b, params.G_boards) for a, b in zip(UNITS, UNITS[1:], strict=False)]
    return links + [("battery", unit, params.G_battery / 2) for unit in (before, after)]


def radiation(params: Inputs = DEFAULTS, *, seed: int = 2026) -> list[tuple[str, str, float]]:
    """Enclosure of panels and split stack, then the gaps inside the stack."""
    units = tuple((unit, value(f"{unit}_length")) for unit in UNITS)
    own = {} if params.payload_eps is None else {"payload": params.payload_eps}
    links = list(interior(seed=seed, eps=params.inner_eps, units=units, own_eps=own).links)
    links += [("battery", unit, params.R_battery / 2) for unit in UNITS[:2]]
    # The battery blocks the view between the first two units.
    return links + [
        (a, b, board_exchange_area(params.board_eps))
        for a, b in zip(UNITS[1:], UNITS[2:], strict=False)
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


def main(steps: int = 180) -> None:
    import cubesat_cases as cases  # it imports this module

    orbits = {
        "hot operating": ("long edge to Sun", (1800.0, "hot_olr", 70.218)),
        "hot transmit": ("long edge to Sun", (1800.0, "hot_olr", 70.218)),
        "cold operating": ("nadir", (1800.0, "cold_olr", 0.0)),
        "cold survival": ("+x end to Sun", (1800.0, "cold_olr", 56.0)),
    }
    print("Extreme temperatures [degC], 1800 s environments. G: W/K between two units.\n")
    print("| Mode | G | " + " | ".join((*UNITS, "battery")) + " |")
    print("|---" * (len(UNITS) + 3) + "|")
    for mode in cases.MODES:
        if mode.name not in orbits:
            continue
        attitude, (averaging, environment, beta) = orbits[mode.name]
        env = design_environments(value("inclination"), averaging)[environment]
        table = cube.case_table(cases.units(attitude, beta), env, load_w=mode.draw_w)
        period = CircularOrbit(value("altitude"), beta).period
        total = {"stack": mode.draw_w - mode.power["battery"], "battery": mode.power["battery"]}
        one = cube.periodic_run(table, period, steps, builder=partial(cube.build, power=total))
        print(f"| {mode.name} | one node | {_row(one, [6] * len(UNITS) + [7], mode.hot)} |")
        for G in (0.01, value("G_boards"), 0.1, 0.2):
            builder = partial(build, power=mode.power, params=Inputs(G_boards=G))
            run = cube.periodic_run(table, period, steps, nodes=NODES, builder=builder)
            print(f"| {mode.name} | {G:g} | {_row(run, list(range(6, len(NODES))), mode.hot)} |")


if __name__ == "__main__":
    main()
