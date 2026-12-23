"""3U CubeSat against its illustrative limits, with allowance and evidence (D-043).

    python examples/cubesat_requirements.py   (about two minutes)

Every operating limit is checked in the orbits that set the envelope of its part
in examples/cubesat_cases.py, one for each operating mode. A single node of a
part can be a little more extreme elsewhere. The uncertainty allowance is
computed for the same orbit from the ranges of D-042 and D-044. The attitudes in
which the cells cannot deliver the operating load count as missing results.
"""

from __future__ import annotations

from functools import partial

import cubesat_3u as cube
import cubesat_boards as boards
import cubesat_cases as cases
import cubesat_uncertainty as study
from cubesat_3u_data import DATA, value

from thermal_network import (
    Allowance,
    Assessment,
    CircularOrbit,
    MissionCase,
    MissionMode,
    Requirement,
    assess,
    design_environments,
    governing_case,
    solve_mission,
)

HOT, TRANSMIT, COLD, SURVIVAL = cases.MODES
ORBITS = 12  # the last one is assessed
ZERO_C = 273.15
ENDS = ("+x end to Sun", "-x end to Sun")  # no orbit there carries an operating load
OPERATING = (HOT.name, TRANSMIT.name, COLD.name)


def _setting(averaging: float, hot_beta: float, cold: str) -> tuple[study.Orbit, ...]:
    """The orbits with the hottest value in both hot modes and with the coldest value."""
    hot = ("long edge to Sun", (averaging, "hot_olr", hot_beta))
    return ((HOT, *hot), (TRANSMIT, *hot), (COLD, "nadir", (averaging, cold, 0.0)))


SETTING: dict[str, tuple[study.Orbit, ...]] = {
    # from the envelopes that examples/cubesat_cases.py prints
    "battery": _setting(1800.0, -70.218, "cold_olr"),
    "payload": _setting(896.0, -70.218, "cold_olr"),
    "obc": _setting(128.0, 70.218, "cold_combined"),
    "transceiver": _setting(128.0, 70.218, "cold_combined"),
    "magnetorquer": _setting(128.0, 70.218, "cold_olr"),
    "long faces": _setting(128.0, 70.218, "cold_olr"),
    "end faces": _setting(16.0, 70.218, "cold_olr"),
}


def requirements(part: str) -> list[Requirement]:
    """Both operating limits of every node of a part, and its unknown survival limit."""
    limit = cases.LIMITS[part]
    low, high = (value(name) + ZERO_C for name in (limit, limit + "_max"))
    source = DATA[limit].source
    out = []
    for node in cases.PARTS[part]:
        out += [
            Requirement(f"MAX {node}", node, source, upper_k=high, modes=OPERATING),
            Requirement(f"MIN {node}", node, source, lower_k=low, modes=OPERATING),
        ]
        if part not in ("end faces", "long faces"):
            unknown = "no survival limit available"
            out.append(Requirement(f"SURVIVAL {node}", node, unknown, modes=(SURVIVAL.name,)))
    return out


def allowances(orbit: study.Orbit, wanted: list[Requirement]) -> dict[str, Allowance]:
    """Range shifts of D-042 in this orbit, for the extreme that each limit is about."""
    evaluate = study.response(orbit, steps=90)
    shifts = study.range_shifts(evaluate, evaluate(study.NOMINAL))
    source = "14 inputs, mostly with ECSS-E-HB-31-03A ranges (D-042, D-044)"
    out = {}
    for r in wanted:
        side = "min" if r.upper_k is None else "max"
        out[r.id] = Allowance(study.combined(shifts, f"{r.node}_{side}_K"), source)
    return out


def check(
    orbit: study.Orbit, wanted: list[Requirement], steps: int = 360
) -> dict[str, Assessment | None]:
    """Assess one orbit, None for each requirement if the cells cannot carry the load."""
    mode, attitude, key = orbit
    if mode.load_w > cases.cell_output(attitude, key):
        return dict.fromkeys(r.id for r in wanted)
    averaging, environment, beta = key
    env = design_environments(value("inclination"), averaging)[environment]
    table = cube.case_table(cases.units(attitude, beta), env, load_w=mode.load_w)
    period = CircularOrbit(value("altitude"), beta).period
    builder = partial(boards.build, power=mode.power)
    model = builder(cube.steady_start(table, period, nodes=boards.NODES, builder=builder))
    case = MissionCase(period, (MissionMode(0.0, mode.name),), repeats=ORBITS)
    run, finer = (solve_mission(model, case, period / n, table) for n in (steps, 2 * steps))
    given = allowances(orbit, wanted) if mode is not SURVIVAL else {}
    results = assess(model, run, wanted, given, finer=finer, startup_cycles=ORBITS - 1)
    return {a.requirement.id: a for a in results}


def assess_part(part: str, steps: int = 360) -> list[tuple[str | None, Assessment, Assessment]]:
    """Governing case of every requirement: its name, its own result and the verdict overall."""
    wanted = requirements(part)
    orbits = {f"{orbit[0].name}, {orbit[1]}": orbit for orbit in SETTING[part]}
    for mode in (HOT, TRANSMIT, COLD):
        key = next(orbit[2] for orbit in SETTING[part] if orbit[0].hot is mode.hot)
        orbits |= {f"{mode.name}, {end}": (mode, end, key) for end in ENDS}
    if part not in ("end faces", "long faces"):
        orbits["survival, +x end to Sun"] = study.SETTING["survival"]
    results = {name: check(orbit, wanted, steps) for name, orbit in orbits.items()}
    out = []
    for r in wanted:
        by_case = {name: found[r.id] for name, found in results.items()}
        if r.modes == (SURVIVAL.name,):
            by_case = {k: a for k, a in by_case.items() if k.startswith("survival")}
        name, overall = governing_case(r, by_case)
        found = {k: a for k, a in by_case.items() if a is not None}
        _, own = governing_case(r, found)
        out.append((name, own, overall))
    return out


def main() -> None:
    print("All limits and most inputs are illustrative. Temperatures in degC, margins in K.\n")
    print("| Requirement | Limit | Reached | Margin | Allowance | Left | Numerical error "
          "| Orbits run | Verdict | Set by |")  # fmt: skip
    print("|---" * 10 + "|")
    beyond = []
    incomplete: dict[str, list[str]] = {}
    for part in SETTING:
        for name, own, overall in assess_part(part):
            r = own.requirement
            upper = r.upper_k is not None
            limit = r.upper_k if upper else r.lower_k
            cells = ["not known", "", "", "", "", ""]
            if limit is not None and own.margin_k is not None:
                reached = own.highest_k if upper else own.lowest_k
                assert reached is not None and own.allowance is not None
                assert own.adjusted_margin_k is not None and own.numerical_k is not None
                cells = [f"{limit - ZERO_C:.0f}", f"{reached - ZERO_C:.1f}",
                         f"{own.margin_k:+.1f}", f"{own.allowance.kelvin:.1f}",
                         f"{own.adjusted_margin_k:+.1f}", f"{own.numerical_k:.2f}"]  # fmt: skip
            print(f"| {r.id} | {' | '.join(cells)} | {own.verdict} | {overall.verdict} | {name} |")
            if own.breaches:
                start = own.breaches[0][0] % (own.breaches[-1][1] / ORBITS)
                beyond.append(
                    f"{r.id}: {own.breach_s / 60:.0f} min per orbit in {len(own.breaches)} "
                    f"interval(s), the first from {start / 60:.0f} min"
                )
            if own.verdict != overall.verdict:
                incomplete.setdefault(overall.reason, []).append(r.id)
    print("\nTime beyond the limit, without allowance:")
    print("\n".join(beyond))
    for reason, ids in incomplete.items():
        print(f"\nNot assessed because of {reason}:\n{', '.join(ids)}")


if __name__ == "__main__":
    main()
