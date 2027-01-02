"""How far the numerical error of ``assess`` can be trusted (D-043), on random models.

1. Distance from the periodic state of radiating networks: the linear estimate of
   ``periodic_error`` and the one inside ``assess`` against ``solve_periodic``.
2. A thermostat that never repeats its pattern: the change between two halves of the
   assessed cycles against what the extremes really do within 200 cycles.

Run:  python experiments/verdict_errors.py  (about 20 minutes)
"""

from __future__ import annotations

import argparse

import numpy as np
from numpy.typing import NDArray

from thermal_network import (
    Allowance,
    Heater,
    MissionCase,
    MissionMode,
    MissionResult,
    Model,
    Requirement,
    assess,
    periodic_error,
    solve_mission,
    solve_periodic,
)

LONG, STARTUP = 200, 4  # cycles
COUNTS = (2, 4, 8, 12, 16, 24, 32)
NOTICED = 0.05  # K


def random_network(rng: np.random.Generator) -> tuple[Model, MissionCase]:
    """A chain of one to five nodes that radiates to space and sees two load levels."""
    n = int(rng.integers(1, 6))
    names = [f"n{i}" for i in range(n)]
    m = Model()
    for name in names:
        C = 10 ** rng.uniform(1.5, 4.5)
        m.add_node(name, C, rng.uniform(200, 330), q=rng.uniform(0, 3))
    m.add_boundary("space", 3.0)
    m.add_boundary("base", rng.uniform(230, 310))
    m.add_radiative_link(names[0], "space", rng.uniform(0.005, 0.05))
    if n > 1:
        m.add_conductor(names[-1], "base", 10 ** rng.uniform(-2, 0))
    for a, b in zip(names, names[1:], strict=False):
        if rng.random() < 0.6:
            m.add_conductor(a, b, 10 ** rng.uniform(-2, 0))
        else:
            m.add_radiative_link(a, b, rng.uniform(0.002, 0.03))
    hot = names[int(rng.integers(0, n))]
    on = MissionMode(0.0, "on", {hot: rng.uniform(0, 12)})
    off = MissionMode(rng.uniform(1000, 4000), "off")
    return m, MissionCase(5400.0, (on, off), repeats=int(rng.integers(1, 7)))


def distances(count: int) -> None:
    rng = np.random.default_rng(7)
    short, worst, difference, unsettled = 0, 0.0, 0.0, []
    for _ in range(count):
        m, case = random_network(rng)
        run, finer = (solve_mission(m, case, dt) for dt in (60.0, 30.0))
        first = next(s.first for s in run.spans if s.cycle == case.repeats - 1)
        true = float(np.abs(solve_periodic(m, case, 60.0).T - run.T[first:]).max())
        linear = max(map(abs, periodic_error(m, run).values()))
        if true > 1.001 * linear + 1e-3:
            short, worst = short + 1, max(worst, true - linear)
        # Judged as repeated operation minus judged as it is: the distance alone.
        r = Requirement("R", "n0", "none", lower_k=100.0)
        zero, start = {"R": Allowance(0.0, "none")}, case.repeats - 1
        a, b = (
            assess(m, run, [r], zero, finer=finer, startup_cycles=start, periodic=p)[0]
            for p in (True, False)
        )
        assert a.numerical_k is not None and b.numerical_k is not None
        inside = a.numerical_k - b.numerical_k
        if np.isinf(inside):
            unsettled.append(true)
        else:
            difference = max(difference, abs(inside - true))
    print(f"\n## Distance from the periodic state, {count} random networks\n")
    print(f"Linear estimate too small in {short}, by up to {worst:.0f} K.")
    print(f"Estimate inside assess: within {difference:.1e} K of the true distance.")
    if unsettled:
        print(f"No estimate in {len(unsettled)}, all at least {min(unsettled):.0f} K away.")


def random_mission(rng: np.random.Generator) -> MissionResult:
    """A battery on a thermostat next to a board that is switched on once per cycle."""
    m = Model()
    m.add_node("battery", rng.uniform(100, 500), 276.0)
    m.add_node("board", rng.uniform(50, 300), 280.0)
    m.add_boundary("structure", rng.uniform(240, 262))
    m.add_conductor("battery", "structure", rng.uniform(0.03, 0.08))
    m.add_conductor("battery", "board", rng.uniform(0.02, 0.1))
    m.add_conductor("board", "structure", rng.uniform(0.01, 0.05))
    low = rng.uniform(273, 277)
    h = Heater("h", "battery", "battery", rng.uniform(2.5, 5), low, low + rng.uniform(2, 4), 60)
    on = rng.uniform(1000, 3000)
    modes = (
        MissionMode(0.0, "idle"),
        MissionMode(on, "payload", {"board": rng.uniform(0.1, 1.5)}),
        MissionMode(on + rng.uniform(300, 2000), "idle"),
    )
    case = MissionCase(rng.uniform(5400, 5900), modes, repeats=STARTUP + LONG)
    return solve_mission(m, case, 30.0, heaters=[h])


def extremes(run: MissionResult) -> dict[str, NDArray[np.float64]]:
    """Lowest and highest battery temperature per cycle, by the time a limit may hold."""
    T = run.T[:, run.nodes.index("battery")]
    out = {k: np.empty((LONG, 2)) for k in ("at switch-on", "in one mode", "all the time")}
    for cycle in range(LONG):
        spans = [s for s in run.spans if s.cycle == cycle + STARTUP]
        payload = [s for s in spans if s.mode.name == "payload"]
        ranges = {
            "at switch-on": T[payload[0].first : payload[0].first + 1],
            "in one mode": T[payload[0].first : payload[-1].last + 1],
            "all the time": T[spans[0].first : spans[-1].last + 1],
        }
        for name, x in ranges.items():
            out[name][cycle] = x.min(), x.max()
    return out


def drifting(count: int) -> None:
    rng = np.random.default_rng(3)
    names = ("at switch-on", "in one mode", "all the time")
    over: dict[tuple[str, int], list[float]] = {(k, n): [] for k in names for n in COUNTS}
    for _ in range(count):
        for name, x in extremes(random_mission(rng)).items():
            low, high = x[:, 0], x[:, 1]
            for n in COUNTS:
                a, b = slice(0, n // 2), slice(n // 2, n)
                change = max(abs(low[a].min() - low[b].min()), abs(high[a].max() - high[b].max()))
                missed = max(low[:n].min() - low.min(), high.max() - high[:n].max())
                over[name, n].append(missed - change)
    print(f"\n## Thermostats, {count} random missions, {LONG} cycles as the truth\n")
    print(f"Missions in which the two halves miss more than {NOTICED} K, and the most they miss.\n")
    print("| Cycles | " + " | ".join(names) + " |")
    print("|---:|" + "---:|" * len(names))
    for n in COUNTS:
        cells = []
        for name in names:
            v = np.array(over[name, n])
            cells.append(f"{np.sum(v > NOTICED)}, {max(0.0, v.max()):.2f} K")
        print(f"| {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--networks", type=int, default=1000)
    parser.add_argument("--missions", type=int, default=200)
    args = parser.parse_args()
    distances(args.networks)
    drifting(args.missions)
