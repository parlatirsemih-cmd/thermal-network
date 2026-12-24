"""3U CubeSat against its temperature limits, with allowance and evidence (D-043, D-046).

    python examples/cubesat_requirements.py   (about three minutes)

The baseline has to operate in nadir pointing and with a long face to the Sun. In
survival mode a long edge to the Sun may last as well. Every limit is checked in
the orbits that set the envelope of its part in examples/cubesat_cases.py, one
for each power mode. A single node of a part can be a little more extreme
elsewhere. The uncertainty allowance is computed for the same orbit from the
ranges of D-042, D-044 and D-053.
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
    LoadTable,
    MissionCase,
    MissionMode,
    MissionResult,
    Model,
    Requirement,
    assess,
    design_environments,
    governing_case,
    heat_flows,
    solve_mission,
)

HOT, TRANSMIT, COLD, HOT_SURVIVAL, SURVIVAL = cases.MODES
Setting = dict[str, tuple[study.Orbit, ...]]
ORBITS = 12  # without thermostats, the last one is assessed
STARTUP, ASSESSED = 16, 8  # orbits with thermostats
TOL_DRAW = 0.02  # W, accepted change of the average heater power between two runs
ZERO_C = 273.15


def operating(
    hot: float, cold: float, environment: str, beta: float = 70.218
) -> tuple[study.Orbit, ...]:
    """Hottest and coldest operating orbits, nadir pointing for every part. hot and cold:
    averaging times [s] of the environments, environment: the coldest one, beta: of the
    hottest orbit without the transmitter."""
    return (
        (HOT, "nadir", (hot, "hot_olr", beta)),
        (TRANSMIT, "nadir", (hot, "hot_olr", 70.218)),
        (COLD, "nadir", (cold, environment, 0.0)),
    )


def survival(hot: float, cold: float, environment: str) -> tuple[study.Orbit, ...]:
    edge = ("long edge to Sun", (hot, "hot_olr", -70.218))
    return ((HOT_SURVIVAL, *edge), (SURVIVAL, "nadir", (cold, environment, 0.0)))


SETTING: Setting = {
    # from the envelopes that examples/cubesat_cases.py prints
    "battery": operating(896.0, 1800.0, "cold_olr") + survival(896.0, 1800.0, "cold_olr"),
    "payload": operating(128.0, 128.0, "cold_combined") + survival(128.0, 128.0, "cold_combined"),
    "converter": operating(128.0, 128.0, "cold_combined"),
    "obc": operating(128.0, 128.0, "cold_combined"),
    "transceiver": operating(128.0, 128.0, "cold_combined"),
    "magnetorquer": operating(128.0, 16.0, "cold_combined"),
    "long faces": operating(128.0, 128.0, "cold_olr"),
    "end faces": operating(16.0, 16.0, "cold_olr"),
}


def requirements(part: str) -> list[Requirement]:
    """Operating and survival limits of every node of a part, unknown ones included."""
    out = []
    for prefix, modes in (
        ("", (HOT.name, TRANSMIT.name, COLD.name)),
        ("SURVIVAL ", (HOT_SURVIVAL.name, SURVIVAL.name)),
    ):
        name = ("survival_" if prefix else "") + cases.LIMITS[part]
        for node in cases.PARTS[part]:
            if name in DATA:
                low, high = (value(n) + ZERO_C for n in (name, name + "_max"))
                source = DATA[name].source
                out += [
                    Requirement(f"{prefix}MAX {node}", node, source, upper_k=high, modes=modes),
                    Requirement(f"{prefix}MIN {node}", node, source, lower_k=low, modes=modes),
                ]
            else:
                unknown = "no survival limit available"
                out.append(Requirement(f"{prefix}{node}", node, unknown, modes=modes))
    return out


def simulate(
    orbit: study.Orbit, design: boards.Design, steps: int
) -> tuple[Model, MissionResult, LoadTable, dict[str, float]] | None:
    """Repeat one orbit from its mean state, with the average power [W] of each heater.

    The cells deliver the electricity of the heaters and its losses too. Its average is
    found by repeating the run. None if the cells cannot sustain the orbit.
    """
    mode, attitude, key = orbit
    averaging, environment, beta = key
    env = design_environments(value("inclination"), averaging)[environment]
    period = CircularOrbit(value("altitude"), beta).period
    params = design.inputs()
    repeats = STARTUP + ASSESSED if design.heaters else ORBITS
    draw = {h.name: 0.0 for h in design.heaters}
    power = cases.power(mode, beta, design)
    model = None
    for _ in range(10):
        used = sum(draw.values())
        lost = boards.with_losses({"heaters": used})["converter"]
        load = cases.cell_load(mode, attitude, key, design, extra_w=used + lost)
        if load is None:
            return None
        table = cube.case_table(cases.units(attitude, beta), env, params=params, load_w=load)
        if model is None:  # keep the start, so that runs with other steps can be compared
            builder = partial(boards.build, power=power, params=params)
            model = builder(cube.steady_start(table, period, nodes=boards.NODES, builder=builder))
        heat = {"converter": power["converter"] + lost}
        case = MissionCase(period, (MissionMode(0.0, mode.name, heat),), repeats=repeats)
        run = solve_mission(model, case, period / steps, table, design.heaters)
        previous = draw
        cycles = range(STARTUP, repeats)
        flows = [heat_flows(model, run, table, k) for k in cycles] if design.heaters else []
        draw = {h: sum(f.heater_j[h] for f in flows) / len(cycles) / period for h in draw}
        if all(abs(draw[h] - previous[h]) <= TOL_DRAW for h in draw):
            return model, run, table, draw
    raise RuntimeError("the average heater power did not settle in 10 runs")


def allowances(
    orbit: study.Orbit, wanted: list[Requirement], design: boards.Design, heat: dict[str, float]
) -> dict[str, Allowance]:
    """Range shifts of D-042 in this orbit, for the extreme that each limit is about."""
    inputs = study.inputs_of(design)
    evaluate = study.response(orbit, steps=90, design=design, heat=heat)
    nominal = evaluate({k: p.nominal for k, p in inputs.items()})
    shifts = study.range_shifts(evaluate, nominal, inputs)
    source = f"{len(inputs)} inputs, mostly with ECSS-E-HB-31-03A ranges (D-042, D-044)"
    out = {}
    for r in wanted:
        side = "min" if r.upper_k is None else "max"
        out[r.id] = Allowance(study.combined(shifts, f"{r.node}_{side}_K"), source)
        if side == "min" and r.node in heat:  # its thermostat reacts if the node gets colder
            held = "held by a thermostat, the uncertainty is covered by the heater power (D-047)"
            out[r.id] = Allowance(0.0, held)
    return out


def check(
    orbit: study.Orbit,
    wanted: list[Requirement],
    steps: int = 360,
    design: boards.Design = boards.BASELINE,
) -> dict[str, Assessment | None]:
    """Assess one orbit, None for each requirement if the cells cannot carry the load."""
    found = simulate(orbit, design, steps)
    if found is None:
        return dict.fromkeys(r.id for r in wanted)
    model, run, table, draw = found
    period = float(run.t[-1]) / (run.spans[-1].cycle + 1)
    case = MissionCase(period, (run.spans[0].mode,), repeats=run.spans[-1].cycle + 1)
    finer = solve_mission(model, case, period / (2 * steps), table, design.heaters)
    relevant = [r for r in wanted if orbit[0].name in r.modes]
    heat = {h.node: draw[h.name] for h in design.heaters}
    given = allowances(orbit, relevant, design, heat)
    startup = STARTUP if design.heaters else ORBITS - 1
    results = assess(model, run, wanted, given, finer=finer, startup_cycles=startup)
    return {a.requirement.id: a for a in results}


def assess_part(
    part: str,
    steps: int = 360,
    setting: Setting = SETTING,
    design: boards.Design = boards.BASELINE,
) -> list[tuple[str | None, Assessment]]:
    """Governing case and verdict of every requirement of a part."""
    wanted = requirements(part)
    results = {f"{o[0].name}, {o[1]}": check(o, wanted, steps, design) for o in setting[part]}
    out: list[tuple[str | None, Assessment]] = []
    for r in wanted:
        needed = {k: found[r.id] for k, found in results.items() if k.split(",")[0] in r.modes}
        if not needed:  # nothing to compare with an unknown limit
            out.append((None, Assessment(r, "not assessed", "no limit given")))
        else:
            out.append(governing_case(r, needed))
    return out


def report(setting: Setting = SETTING, design: boards.Design = boards.BASELINE) -> None:
    print("Temperatures in degC, margins in K.\n")
    print("| Requirement | Limit | Reached | Margin | Allowance | Left | Numerical error "
          "| Verdict | Set by |")  # fmt: skip
    print("|---" * 9 + "|")
    beyond = []
    for part in setting:
        for name, a in assess_part(part, setting=setting, design=design):
            r = a.requirement
            upper = r.upper_k is not None
            limit = r.upper_k if upper else r.lower_k
            cells = ["not known" if limit is None else f"{limit - ZERO_C:.0f}", *[""] * 5]
            if limit is not None and a.margin_k is not None:
                reached = a.highest_k if upper else a.lowest_k
                assert reached is not None and a.allowance is not None
                assert a.adjusted_margin_k is not None and a.numerical_k is not None
                cells[1:] = [f"{reached - ZERO_C:.1f}", f"{a.margin_k:+.1f}",
                             f"{a.allowance.kelvin:.1f}", f"{a.adjusted_margin_k:+.1f}",
                             f"{a.numerical_k:.2f}"]  # fmt: skip
            print(f"| {r.id} | {' | '.join(cells)} | {a.verdict} | {name or a.reason} |")
            if a.breaches:
                cycles = ASSESSED if design.heaters else 1
                beyond.append(f"{r.id}: {a.breach_s / 60 / cycles:.0f} min per orbit")
    if beyond:
        print("\nTime beyond the limit, without allowance:\n" + "\n".join(beyond))


if __name__ == "__main__":
    report()
