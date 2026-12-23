"""Run times of the solver: the 3U example and a plate with more and more nodes (D-051).

    python experiments/benchmark.py [--repeats 5] [--largest 30]

Prints the median wall time of several runs with the machine and the versions. The
times belong to this machine only. Every orbit has 360 time steps.

- 3U: panels, four electronics units, battery and space, the selected design of D-047 in
  its hottest orbit (examples/cubesat_boards.py).
- Plate: n x n nodes of an aluminium plate, both sides radiate to space, 5 W in one
  corner, sunlight with an eclipse. A heavier case than a chain of nodes, since the
  matrices are dense whatever the number of links.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_boards as boards  # noqa: E402
import cubesat_cases as cases  # noqa: E402
import cubesat_design as study  # noqa: E402
from cubesat_3u import case_table  # noqa: E402
from cubesat_3u_data import value  # noqa: E402

from thermal_network import (  # noqa: E402
    CircularOrbit,
    LoadTable,
    MissionCase,
    MissionMode,
    Model,
    design_environments,
    solve_periodic,
    solve_steady,
    solve_transient,
)

STEPS = 360
SIDE, THICKNESS = 0.3, 2e-3  # m, plate
EPS, ALPHA, SUN = 0.8, 0.5, 1361.0  # illustrative coating, sunlight on one side [W/m^2]


def median_time(run: Callable[[], object], repeats: int) -> float:
    """Median wall time [s] after one run that is not counted."""
    times = []
    for _ in range(repeats + 1):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])


def plate(n: int, orbit: CircularOrbit) -> tuple[Model, LoadTable]:
    cell = (SIDE / n) ** 2
    model = Model()
    capacity = value("al_density") * value("al_specific_heat") * THICKNESS * cell
    for k in range(n * n):
        model.add_node(f"p{k}", capacity, 290.0, 5.0 if k == 0 else 0.0)
    model.add_boundary("space", 2.7)
    G = value("al_conductivity") * THICKNESS  # square cells, so width / length is one
    for k in range(n * n):
        model.add_radiative_link(f"p{k}", "space", 2 * EPS * cell)
        if k % n < n - 1:
            model.add_conductor(f"p{k}", f"p{k + 1}", G)
        if k + n < n * n:
            model.add_conductor(f"p{k}", f"p{k + n}", G)
    ((enter, leave),) = orbit.eclipse_intervals(orbit.period)
    times = np.array([0.0, enter, enter, leave, leave, orbit.period])
    heat = ALPHA * SUN * cell * np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    return model, LoadTable(times, {f"p{k}": heat for k in range(n * n)})


def spacecraft(repeats: int) -> None:
    mode, attitude, (averaging, environment, beta) = study.SETTING["transceiver"][1]
    orbit = CircularOrbit(value("altitude"), beta)
    env = design_environments(value("inclination"), averaging)[environment]
    params = study.SELECTED.inputs()
    cases.units.cache_clear()
    start = time.perf_counter()
    units = cases.units(attitude, beta)
    geometry = time.perf_counter() - start
    model = boards.build(dict.fromkeys(boards.NODES, 290.0), power=mode.power, params=params)
    table = case_table(units, env, params=params, load_w=mode.load_w)
    case = MissionCase(orbit.period, (MissionMode(0.0, mode.name),))
    dt = orbit.period / STEPS
    rows = {
        "orbital loads of six faces, once per orbit": geometry,
        "steady state": median_time(lambda: solve_steady(model), repeats),
        "one orbit": median_time(lambda: solve_transient(model, orbit.period, dt, table), repeats),
        "repeating orbit (solve_periodic)": median_time(
            lambda: solve_periodic(model, case, dt, table), repeats
        ),
    }
    links = len(model.conductors) + len(model.radiative_links)
    print(f"\n3U, {model.n_nodes} nodes, {links} links\n\n| Task | Time [ms] |\n|---|---|")
    for name, seconds in rows.items():
        print(f"| {name} | {1e3 * seconds:.3g} |")


def plates(repeats: int, largest: int) -> None:
    orbit = CircularOrbit(value("altitude"), 0.0)
    print("\nPlate, one orbit\n\n| Nodes | Links | Time [s] |\n|---|---|---|")
    for n in (n for n in (3, 5, 10, 15, 20, 30) if n <= largest):
        model, table = plate(n, orbit)
        seconds = median_time(
            lambda m=model, q=table: solve_transient(m, orbit.period, orbit.period / STEPS, q),
            1 if n > 10 else repeats,
        )
        links = len(model.conductors) + len(model.radiative_links)
        print(f"| {n * n} | {links} | {seconds:.2g} |", flush=True)


def processor() -> str:
    try:  # Linux
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        name = next(line for line in lines if line.startswith("model name"))
        return name.partition(":")[2].strip()
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--largest", type=int, default=30, help="nodes along one plate side")
    args = parser.parse_args()
    print(f"{processor()}, {os.cpu_count()} CPUs, {platform.system()}")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    spacecraft(args.repeats)
    plates(args.repeats, args.largest)


if __name__ == "__main__":
    main()
