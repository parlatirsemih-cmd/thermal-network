"""3U CubeSat over environment, beta, attitude and power mode (D-040, D-046).

The sweep of cubesat_3u.py keeps nadir pointing and one power for all cases.
Here each power mode runs with its own environments and attitudes, and the
electronics stack is split into four units (cubesat_boards.py):

    hot operating    hot environments    hottest value    nadir, long face to Sun
    hot transmit     hot environments    hottest value    nadir, long face to Sun
    cold operating   cold environments   coldest value    nadir, long face to Sun
    hot survival     hot environments    hottest value    all five attitudes
    cold survival    cold environments   coldest value    all five attitudes

The spacecraft has to operate in the first two attitudes only. It must not hold a
long edge or an end at the Sun except in survival mode.

The cells deliver the load of the mode (D-020). An orbit on which they cannot
is not repeatable: the battery drains, and the temperatures depend on how long
that lasts. Such orbits are counted and left out of the envelope. Left out does
not mean harmless.

The two ends of the stack differ. It therefore matters which end points at the
Sun, and with a long side to the Sun also the sign of beta, because it decides
which end the Earth warms. Both are run. In the other attitudes -beta only swaps
opposite faces, so beta >= 0 is enough and the table gives the more extreme of
two opposite faces.

Heaters are off here. Their orbits are in cubesat_design.py.

Run:  python examples/cubesat_cases.py [--quick]   (about twenty minutes, quick: two)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cubesat_3u as cube  # noqa: E402
import cubesat_boards as boards  # noqa: E402
from cubesat_3u_data import DATA, value  # noqa: E402

from thermal_network import (  # noqa: E402
    Attitude,
    CircularOrbit,
    averaging_time,
    design_environments,
)

HOT = ("hot_albedo", "hot_combined", "hot_olr")
COLD = ("cold_albedo", "cold_combined", "cold_olr")
ATTITUDES: dict[str, Callable[[CircularOrbit], Attitude]] = {
    "nadir": lambda orbit: Attitude.nadir(),
    "long face to Sun": lambda orbit: Attitude.sun_pointing(orbit, (0, 0, 1), (1, 0, 0)),
    "long edge to Sun": lambda orbit: Attitude.sun_pointing(orbit, (0, 1, 1), (1, 0, 0)),
    "+x end to Sun": lambda orbit: Attitude.sun_pointing(orbit, (1, 0, 0), (0, 1, 0)),
    "-x end to Sun": lambda orbit: Attitude.sun_pointing(orbit, (-1, 0, 0), (0, 1, 0)),
}
OPERATING = ("nadir", "long face to Sun")  # attitudes in which it has to operate (D-046)
BOTH_SIGNS = ("long face to Sun", "long edge to Sun")  # of beta
PARTS = {
    "end faces": cube.END,
    "long faces": cube.LONG,
    **{unit: (unit,) for unit in boards.UNITS},
    "battery": ("battery",),
}
LIMITS = {part: "limit_" + part.replace(" ", "_").removesuffix("s") for part in PARTS}


@dataclass(frozen=True)
class Mode:
    name: str
    cases: tuple[str, ...]
    hot: bool  # keep the hottest values, otherwise the coldest
    power: dict[str, float]
    operating: bool = True
    short: bool = False  # lasts minutes, so the battery can cover part of the load

    @property
    def load_w(self) -> float:
        return sum(self.power.values())

    @property
    def attitudes(self) -> tuple[str, ...]:
        return OPERATING if self.operating else tuple(ATTITUDES)

    def limit(self, part: str) -> float | None:
        """Limit [degC] for the extreme of this mode, None if there is no source for one."""
        name = LIMITS[part] + ("_max" if self.hot else "")
        name = name if self.operating else "survival_" + name
        return value(name) if name in DATA else None


def _power(prefix: str) -> dict[str, float]:
    return {n: value(f"{prefix}_{n}_power") for n in (*boards.UNITS, "battery")}


MODES = (
    Mode("hot operating", HOT, True, _power("hot")),
    Mode("hot transmit", HOT, True, _power("transmit"), short=True),
    Mode("cold operating", COLD, False, _power("cold")),
    Mode("hot survival", HOT, True, _power("survival"), operating=False),
    Mode("cold survival", COLD, False, _power("survival"), operating=False),
)

Key = tuple[float, str, float]  # averaging time [s], environment, beta [deg]
ORBIT_AVERAGE = 5400.0  # s, longest tabulated average within one orbit


@dataclass
class Sweep:
    """Runs of one mode in one attitude. None marks an orbit without enough power."""

    mode: Mode
    attitude: str
    averaging: dict[str, float]  # node -> averaging time [s]
    design: boards.Design = boards.BASELINE
    runs: dict[Key, cube.Run | None] = field(default_factory=dict)

    def extreme(self, node: str) -> tuple[float, Key] | None:
        """Most extreme temperature [degC] of a node and the run that sets it."""
        found = [
            (temperature(run, node, self.mode.hot), key)
            for key, run in self.runs.items()
            if run is not None and key[0] == self.averaging[node]
        ]
        pick = max if self.mode.hot else min
        return pick(found, key=lambda item: item[0], default=None)


def temperature(run: cube.Run, node: str, hot: bool) -> float:
    column = run.T[:, boards.NODES.index(node)]
    return float(column.max() if hot else column.min()) - 273.15


@cache
def units(attitude: str, beta: float) -> cube.UnitTables:
    orbit = CircularOrbit(value("altitude"), beta)
    return cube.unit_tables(orbit, ATTITUDES[attitude](orbit))


def cell_output(attitude: str, key: Key, design: boards.Design = boards.BASELINE) -> float:
    """Largest orbit-average electrical power of the cells [W]."""
    averaging, case, beta = key
    env = design_environments(value("inclination"), averaging)[case]
    return design.cell_output(units(attitude, beta), env)


def cell_load(
    mode: Mode, attitude: str, key: Key, design: boards.Design = boards.BASELINE, extra_w: float = 0
) -> float | None:
    """Electricity taken from the cells [W], None if they cannot sustain the orbit.

    Whether the orbit repeats is a balance over a whole orbit. It is judged in the
    environment averaged over 90 minutes, not in a shorter extreme (D-046). The
    battery covers what is missing in such an extreme, and in a short mode. Run as
    a steady state, a short mode gives an upper bound of the temperatures.
    """
    load = mode.load_w + extra_w
    if not mode.short and load > cell_output(attitude, (ORBIT_AVERAGE, *key[1:]), design):
        return None
    return min(load, cell_output(attitude, key, design))


def solve(
    mode: Mode,
    attitude: str,
    key: Key,
    steps: int = 180,
    design: boards.Design = boards.BASELINE,
) -> cube.Run | None:
    """Periodic orbit without heaters, or None if the cells cannot deliver the load."""
    averaging, case, beta = key
    load = cell_load(mode, attitude, key, design)
    if load is None:
        return None
    env = design_environments(value("inclination"), averaging)[case]
    params = design.inputs()
    table = cube.case_table(units(attitude, beta), env, params=params, load_w=load)
    period = CircularOrbit(value("altitude"), beta).period
    builder = partial(boards.build, power=mode.power, params=params)
    return cube.periodic_run(table, period, steps, nodes=boards.NODES, builder=builder)


def sweep(
    mode: Mode,
    attitude: str,
    averaging: dict[str, float],
    betas: list[float],
    refine: bool = True,
    design: boards.Design = boards.BASELINE,
) -> Sweep:
    """Run the beta grid, then halve the steps next to every extreme down to
    BETA_STEP_MIN. A neighbour without enough power counts, so an extreme at the
    edge of the usable range is followed up to that edge."""
    out = Sweep(mode, attitude, averaging, design)
    new = {(t, case, b) for t in averaging.values() for case in mode.cases for b in betas}
    while new:
        for key in sorted(new):
            out.runs[key] = solve(mode, attitude, key, design=design)
        new = set()
        for node in averaging if refine else ():
            found = out.extreme(node)
            if found is None:
                continue
            t, case, b = found[1]
            grid = sorted(key[2] for key in out.runs if key[:2] == (t, case))
            i = grid.index(b)
            for other in grid[max(i - 1, 0) : i] + grid[i + 1 : i + 2]:
                if abs(other - b) > cube.BETA_STEP_MIN + 1e-9:
                    new.add((t, case, round(0.5 * (b + other), 3)))
        new -= out.runs.keys()
    return out


def step_error(result: Sweep) -> float:
    """Estimated time-step error [K] of the extremes at P/180 (as in cubesat_3u.py)."""
    changes = {2: 0.0, 4: 0.0}
    finer: dict[tuple[Key, int], cube.Run | None] = {}
    for node in result.averaging:
        found = result.extreme(node)
        if found is None:
            continue
        T, key = found
        for factor in changes:
            if (key, factor) not in finer:
                finer[key, factor] = solve(
                    result.mode, result.attitude, key, 180 * factor, result.design
                )
            run = finer[key, factor]
            assert run is not None  # the power balance does not depend on the step
            changes[factor] = max(changes[factor], abs(temperature(run, node, result.mode.hot) - T))
    return cube.coarse_step_error(changes[2], changes[4])


def part_extreme(result: Sweep, part: str) -> tuple[float, Key] | None:
    found = [e for node in PARTS[part] if (e := result.extreme(node)) is not None]
    pick = max if result.mode.hot else min
    return pick(found, key=lambda item: item[0], default=None)


def averaging_times(design: boards.Design = boards.BASELINE) -> dict[str, float]:
    """Averaging time [s] of the environment for every node, from its time constant."""
    orbit = CircularOrbit(value("altitude"), 0.0)
    builder = partial(boards.build, power=MODES[0].power, params=design.inputs())
    local, _ = cube.time_constants(orbit, units("nadir", 0.0), nodes=boards.NODES, builder=builder)
    return {n: averaging_time(local[n]) for n in boards.NODES}


def main(
    quick: bool = False, design: boards.Design = boards.BASELINE
) -> dict[tuple[str, str], Sweep]:
    averaging = averaging_times(design)
    betas = cube.betas(quick)
    if quick:
        print("PREVIEW ONLY: few beta angles, no refinement and no time-step check.")

    results: dict[tuple[str, str], Sweep] = {}
    error = 0.0
    for mode in MODES:
        for attitude in mode.attitudes:
            grid = [b for b in betas if b >= 0 or attitude in BOTH_SIGNS]
            result = sweep(mode, attitude, averaging, grid, refine=not quick, design=design)
            results[mode.name, attitude] = result
            if not quick:
                error = max(error, step_error(result))
    if error >= cube.TOL_STEP:
        raise RuntimeError(f"time step not converged: {error:.2f} K >= {cube.TOL_STEP} K")

    for mode in MODES:
        side = "hottest" if mode.hot else "coldest"
        print(f"\n## {mode.name}, {mode.load_w:.2f} W, {side} values [degC]\n")
        print("| Attitude | " + " | ".join(PARTS) + " | Orbits without enough power |")
        print("|---" * (len(PARTS) + 2) + "|")
        for attitude in mode.attitudes:
            result = results[mode.name, attitude]
            cells = [part_extreme(result, part) for part in PARTS]
            missing = sum(run is None for run in result.runs.values())
            row = [f"{e[0]:.1f}" if e else "none" for e in cells]
            print(f"| {attitude} | {' | '.join(row)} | {missing} of {len(result.runs)} |")
        for attitude in mode.attitudes:
            result = results[mode.name, attitude]
            weak = [
                cell_output(attitude, (ORBIT_AVERAGE, *key[1:]), design)
                for key, run in result.runs.items()
                if run is None
            ]
            if weak:
                print(
                    f"\n{attitude}: on the orbits left out the cells deliver {min(weak):.3f} to "
                    f"{max(weak):.3f} W, {mode.load_w:.3f} W are needed."
                )
        print(f"\n{'Envelope':12s}  {'T [degC]':>8s}  {'margin [K]':>10s}  set by")
        for part in PARTS:
            found = [
                (*e, attitude)
                for attitude in mode.attitudes
                if (e := part_extreme(results[mode.name, attitude], part))
            ]
            pick = max if mode.hot else min
            T, key, attitude = pick(found, key=lambda item: item[0])
            limit = mode.limit(part)
            margin = "no limit"
            if limit is not None:
                margin = f"{limit - T if mode.hot else T - limit:+.1f}"
            source = f"{attitude}, {key[1]}, beta = {key[2]:g} deg"
            print(f"{part:12s}  {T:8.1f}  {margin:>10s}  {source}")
    runs = sum(len(r.runs) for r in results.values())
    print(f"\n{runs} orbits." + ("" if quick else f" Estimated time-step error {error:.2f} K."))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="preview on a few beta angles")
    main(parser.parse_args().quick)
