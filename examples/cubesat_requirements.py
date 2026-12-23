"""3U CubeSat against its illustrative limits, with allowance and evidence (D-043).

    python examples/cubesat_requirements.py   (about two minutes)

Every operating limit is checked in the hot and in the cold orbit that set the
envelope of its part in examples/cubesat_cases.py. The uncertainty allowance is
computed for the same orbit from the ranges of D-042. The attitude in which the
cells cannot deliver the operating load counts as a missing result.
"""

from __future__ import annotations

from functools import partial

import cubesat_3u as cube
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

HOT, COLD, SURVIVAL = cases.MODES
ORBITS = 12  # the last one is assessed
ZERO_C = 273.15
SETTING: dict[str, tuple[study.Orbit, study.Orbit]] = {
    # part: the orbits with its hottest and its coldest operating temperature
    "battery": (
        (HOT, "long edge to Sun", (1800.0, "hot_olr", 70.218)),
        (COLD, "nadir", (1800.0, "cold_olr", 0.0)),
    ),
    "stack": (
        (HOT, "long edge to Sun", (128.0, "hot_olr", 70.218)),
        (COLD, "nadir", (128.0, "cold_combined", 0.0)),
    ),
    "long faces": (
        (HOT, "long edge to Sun", (128.0, "hot_olr", 70.218)),
        (COLD, "nadir", (128.0, "cold_olr", 0.0)),
    ),
    "end faces": (
        (HOT, "long edge to Sun", (16.0, "hot_olr", 70.218)),
        (COLD, "nadir", (16.0, "cold_olr", 0.0)),
    ),
}
OPERATING = (HOT.name, COLD.name)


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
        if part in ("battery", "stack"):
            unknown = "no survival limit available"
            out.append(Requirement(f"SURVIVAL {node}", node, unknown, modes=(SURVIVAL.name,)))
    return out


def allowances(orbit: study.Orbit, wanted: list[Requirement]) -> dict[str, Allowance]:
    """Range shifts of D-042 in this orbit, for the extreme that each limit is about."""
    evaluate = study.response(orbit, steps=90)
    shifts = study.range_shifts(evaluate, evaluate(study.NOMINAL))
    source = "13 inputs with ECSS-E-HB-31-03A ranges (D-042)"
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
    builder = partial(cube.build, power=mode.power)
    model = builder(cube.steady_start(table, period, builder=builder))
    case = MissionCase(period, (MissionMode(0.0, mode.name),), repeats=ORBITS)
    run, finer = (solve_mission(model, case, period / n, table) for n in (steps, 2 * steps))
    given = allowances(orbit, wanted) if mode is not SURVIVAL else {}
    results = assess(model, run, wanted, given, finer=finer, startup_cycles=ORBITS - 1)
    return {a.requirement.id: a for a in results}


def assess_part(part: str, steps: int = 360) -> list[tuple[str | None, Assessment, Assessment]]:
    """Governing case of every requirement: its name, its own result and the verdict overall."""
    wanted = requirements(part)
    hot, cold = SETTING[part]
    orbits = {
        "hot, long edge to Sun": hot,
        "cold, nadir": cold,
        "hot, end face to Sun": (HOT, "end face to Sun", hot[2]),
        "cold, end face to Sun": (COLD, "end face to Sun", cold[2]),
    }
    results = {name: check(orbit, wanted, steps) for name, orbit in orbits.items()}
    if part in ("battery", "stack"):
        orbit = (SURVIVAL, "end face to Sun", study.SETTING["survival"][2])
        results["survival, end face to Sun"] = check(orbit, wanted, steps)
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
