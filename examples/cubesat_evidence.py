"""Evidence for the review report of the selected 3U design (D-050).

Runs every study that the report quotes and keeps the numbers as plain tables, which
are written as CSV and JSON, read back and compared with those of another run.
Used by cubesat_report.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cubesat_boards as boards
import cubesat_cases as cases
import cubesat_design as design_study
import cubesat_requirements as limits
import cubesat_uncertainty as study
import numpy as np
import scipy
from cubesat_3u import LONG, case_table
from cubesat_3u_data import DATA, unit, value

import thermal_network
from thermal_network import (
    CircularOrbit,
    LoadTable,
    MissionCase,
    MissionMode,
    MissionResult,
    Model,
    design_environments,
    heat_flows,
    hemispherical_emissivity,
    monte_carlo,
    solve_periodic,
)
from thermal_network.design_environments import AVERAGING_TIMES

Row = dict[str, Any]
Table = list[Row]

DESIGN = design_study.SELECTED
ZERO_C = 273.15
SEED, SAMPLES = 817, 256
PASS_S = 600.0  # s, illustrative length of a ground station pass
HEAT_AVERAGE = 1800.0  # s, of the environment in design_study.cold_orbit
TOLERANCE = 1e-3  # K and W, accepted difference between two runs on other machines
TABLES = ("requirements", "temperatures", "heat", "assumptions", "samples", "inputs")

COLDEST_BATTERY = design_study.SETTING["battery"][2]
HOTTEST_TRANSCEIVER = design_study.SETTING["transceiver"][1]
HOTTEST_BATTERY = design_study.SETTING["battery"][1]  # while transmitting
OUTPUTS = {
    "battery hottest": (HOTTEST_BATTERY, ("battery_max_K",)),
    "transceiver hottest": (HOTTEST_TRANSCEIVER, ("transceiver_max_K",)),
    "long faces coldest": (
        design_study.SETTING["long faces"][2],
        tuple(f"{face}_min_K" for face in LONG),
    ),
}
COLUMNS = (*OUTPUTS, "power draw")  # [K], the last one [W]


@dataclass(frozen=True)
class Evidence:
    """Everything the report quotes. Tables are written as CSV, facts as JSON."""

    requirements: Table
    temperatures: Table
    heat: Table
    assumptions: Table
    samples: Table
    inputs: Table
    facts: dict[str, Any]


def outputs(
    x: study.Values,
    heat: dict[str, float],
    *,
    longer: bool = False,
    steps: int = 180,
    ray_seed: int = study.RAY_SEED,
) -> dict[str, float]:
    """The three deciding temperatures [K]. longer: next tabulated averaging time."""
    out = {}
    for name, (orbit, nodes) in OUTPUTS.items():
        mode, attitude, (averaging, environment, beta) = orbit
        if longer:
            averaging = next_average(averaging)
        evaluate = study.response(
            (mode, attitude, (averaging, environment, beta)),
            steps=steps,
            ray_seed=ray_seed,
            design=DESIGN,
            heat={} if mode.hot else heat,
        )
        y = evaluate(x)
        out[name] = (max if mode.hot else min)(y[node] for node in nodes)
    return out


def next_average(averaging: float) -> float:
    return AVERAGING_TIMES[AVERAGING_TIMES.index(averaging) + 1]


def with_two_modes(
    orbit: study.Orbit, node: str, first: dict[str, float], then: dict[str, float], share: float
) -> float:
    """Hottest value [K] of a node if the power changes within every orbit. first and then:
    heat [W] per node, share: part of the orbit that first lasts."""
    _, attitude, (averaging, environment, beta) = orbit
    period = CircularOrbit(value("altitude"), beta).period
    average = share * sum(first.values()) + (1.0 - share) * sum(then.values())
    env = design_environments(value("inclination"), averaging)[environment]
    table = case_table(cases.units(attitude, beta), env, params=DESIGN.inputs(), load_w=average)
    model = boards.build(dict.fromkeys(boards.NODES, 280.0), params=DESIGN.inputs(), power=then)
    modes = (MissionMode(0.0, "first", first), MissionMode(share * period, "then"))
    run = solve_periodic(model, MissionCase(period, modes), period / 360, table)
    return float(run.T[:, model.index(node)].max())


def hottest_with_short_passes(orbit: study.Orbit, node: str) -> float:
    """Hottest value [K] of a node if the transceiver sends for PASS_S per orbit only."""
    beta = orbit[2][2]
    on, off = (cases.power(m, beta, DESIGN) for m in (design_study.TRANSMIT, design_study.HOT))
    share = PASS_S / CircularOrbit(value("altitude"), beta).period
    return with_two_modes(orbit, node, on, off, share)


def hottest_battery_with_one_block() -> float:
    """Hottest battery [K] while operating above HIGH_BETA if the payload runs in one block
    from orbit noon instead of evenly spread."""
    orbit = design_study.SETTING["battery"][0]
    on = boards.with_losses(orbit[0].loads)
    off = boards.with_losses(orbit[0].loads | {"payload": 0.0})
    return with_two_modes(orbit, "battery", on, off, DESIGN.payload_duty)


def assumptions(heat: dict[str, float]) -> Table:
    """What every assumption is worth: changes [K], and [W] of the draw from the cells in
    the environment that leaves the least power."""
    x = design_study.nominal(DESIGN)
    centre = outputs(x, heat)
    _, environment = design_study.power_left(DESIGN)
    orbit = design_study.cold_orbit(environment)
    total = design_study.draw(DESIGN, orbit=orbit)
    rows: Table = []

    def add(
        kind: str, name: str, span: str, source: str, *changes: tuple[str, dict[str, float]]
    ) -> None:
        row: Row = {"kind": kind, "assumption": name, "alternative": span, "source": source}
        for label in ("low", "high"):
            given = dict(changes).get(label, {})
            row |= {f"{column}, {label}": given.get(column, "") for column in COLUMNS}
        rows.append(row)

    def change(y: dict[str, float], need: float) -> dict[str, float]:
        return {k: y[k] - centre[k] for k in centre} | {"power draw": need - total}

    milder = design_study.cold_orbit(environment, next_average(HEAT_AVERAGE))
    add(
        "model",
        "Environment averaged over the time just below the time constant",
        "the next longer tabulated time",
        "D-017",
        ("low", change(outputs(x, heat, longer=True), design_study.draw(DESIGN, orbit=milder))),
    )
    add(
        "model",
        "Transmits all the time",
        f"{PASS_S / 60:.0f} minutes per orbit",
        "illustrative",
        (
            "low",
            {
                name: hottest_with_short_passes(orbit, node) - centre[name]
                for name, orbit, node in (
                    ("battery hottest", HOTTEST_BATTERY, "battery"),
                    ("transceiver hottest", HOTTEST_TRANSCEIVER, "transceiver"),
                )
            },
        ),
    )
    if DESIGN.payload_duty < 1:
        # zero as long as the battery is hotter while transmitting
        block = max(hottest_battery_with_one_block() - centre["battery hottest"], 0.0)
        add(
            "model",
            f"Payload spread evenly over the orbit above a beta of {boards.HIGH_BETA:g} deg",
            f"on in one block of {DESIGN.payload_duty:.0%} of the orbit",
            "D-053",
            ("low", {"battery hottest": block}),
        )
    board = hemispherical_emissivity(value("board_eps"))
    converted = x | {"board_eps": board}
    add(
        "model",
        "Emissivity of the boards read as a hemispherical value",
        f"{board:.2f} instead of {value('board_eps'):.2f}, if the table gives the normal one",
        "AFRL Table 3.23 does not say which one it is; conversion of D-052",
        (
            "low",
            change(outputs(converted, heat), design_study.draw(DESIGN, converted, orbit)),
        ),
    )
    watts = design_study.shifts(DESIGN, environment)
    for name, p in study.inputs_of(DESIGN).items():
        ends = []
        for side, label in enumerate(("low", "high")):
            at = p.nominal + (2 * side - 1) * p.half_width
            y = outputs(x | {name: at}, heat)
            ends.append((label, change(y, total + watts[name][side]["draw"])))
        span = f"{p.nominal - p.half_width:.3g} to {p.nominal + p.half_width:.3g}"
        add("input", name, span, p.source, *ends)
    return rows


def numerics(heat: dict[str, float]) -> dict[str, Any]:
    """Changes of the deciding temperatures [K] by the numerical settings alone."""
    x = design_study.nominal(DESIGN)
    centre = outputs(x, heat)
    finer = outputs(x, heat, steps=360)
    rays = outputs(x, heat, ray_seed=study.RAY_SEED + 1)
    return {
        "half_the_time_step_K": max(abs(finer[k] - centre[k]) for k in centre),
        "other_ray_seed_K": max(abs(rays[k] - centre[k]) for k in centre),
        "steps_per_orbit": 180,
        "ray_seed": study.RAY_SEED,
    }


def sample(samples: int) -> tuple[Table, dict[str, Any]]:
    """Random draws of all inputs in the two hot orbits, and their percentiles [degC]."""
    inputs = study.inputs_of(DESIGN)
    rows: Table = [{"draw": i + 1} for i in range(samples)]
    facts: dict[str, Any] = {"samples": samples, "seed": SEED}
    for name in ("battery hottest", "transceiver hottest"):
        orbit, (node,) = OUTPUTS[name]
        evaluate = study.response(orbit, steps=90, design=DESIGN)
        mc = monte_carlo(evaluate, inputs, samples=samples, seed=SEED)
        if mc.failures:
            raise RuntimeError(f"{mc.failures} of {samples} draws failed in {name}")
        for row, draw in zip(rows, mc.samples, strict=True):
            row |= draw.inputs  # the same draws in both orbits
            row[f"{name} [degC]"] = draw.outputs[node] - ZERO_C
        s = mc.summary()[node]
        facts[name] = {k: getattr(s, k) - ZERO_C for k in ("p05", "p50", "p95")}
    return rows, facts


def check_limits(steps: int) -> Table:
    rows: Table = []
    for part, orbits in design_study.SETTING.items():
        by_name = {f"{mode.name}, {attitude}": key for mode, attitude, key in orbits}
        for case, a in limits.assess_part(part, steps, design_study.SETTING, DESIGN):
            r = a.requirement
            upper = r.upper_k is not None
            limit = r.upper_k if upper else r.lower_k
            reached = a.highest_k if upper else a.lowest_k
            averaging, environment, beta = by_name[case] if case else ("", "", "")
            period = CircularOrbit(value("altitude"), float(beta or 0.0)).period
            first = a.breaches[0][0] if a.breaches else None
            worst, breach = ("" if t is None else t % period / 60.0 for t in (a.worst_at_s, first))
            rows.append(
                {
                    "requirement": r.id,
                    "node": r.node,
                    "limit [degC]": "" if limit is None else limit - ZERO_C,
                    "reached [degC]": "" if reached is None else reached - ZERO_C,
                    "margin [K]": "" if a.margin_k is None else a.margin_k,
                    "allowance [K]": "" if a.allowance is None else a.allowance.kelvin,
                    "numerical error [K]": "" if a.numerical_k is None else a.numerical_k,
                    "beyond the limit [s]": a.breach_s,
                    "first beyond after noon [min]": breach,
                    "verdict": a.verdict,
                    "reason": a.reason,
                    "set by": case or "",
                    "environment": environment,
                    "averaged over [s]": averaging,
                    "beta [deg]": beta,
                    "reached after noon [min]": worst,
                    "source of the limit": r.source,
                }
            )
    return rows


def curves(steps: int) -> tuple[Table, Table, float]:
    """The hottest transmitting and the coldest operating case, with heaters.

    Temperatures of the last orbit, the average heat into every node by path, and the
    largest imbalance of a node [W].
    """
    temperatures: Table = []
    heat: Table = []
    imbalance = 0.0
    for orbit in (HOTTEST_TRANSCEIVER, COLDEST_BATTERY):
        found = limits.simulate(orbit, DESIGN, steps)
        if found is None:
            raise RuntimeError(f"the cells cannot sustain {orbit[0].name}")
        model, run, loads, _ = found
        rows, residual = heat_paths(orbit[0].name, model, run, loads)
        heat += rows
        imbalance = max(imbalance, residual)
        last = [s for s in run.spans if s.cycle == run.spans[-1].cycle]
        eclipses = CircularOrbit(value("altitude"), orbit[2][2]).eclipse_intervals(
            float(run.t[last[-1].last] - run.t[last[0].first])
        )
        for k in range(last[0].first, last[-1].last + 1):
            t = float(run.t[k] - run.t[last[0].first])
            temperatures.append(
                {
                    "case": orbit[0].name,
                    "time [s]": t,
                    "eclipse": int(any(a <= t <= b for a, b in eclipses)),
                    **{
                        f"{n} [degC]": float(run.T[k, model.index(n)]) - ZERO_C
                        for n in boards.NODES
                    },
                }
            )
    return temperatures, heat, imbalance


def heat_paths(
    case: str, model: Model, run: MissionResult, loads: LoadTable
) -> tuple[Table, float]:
    """Heat [W] into every node by path, averaged over the assessed orbits."""
    last = run.spans[-1].cycle
    flows = [heat_flows(model, run, loads, k) for k in range(limits.STARTUP, last + 1)]
    duration = sum(f.duration_s for f in flows)
    rows: Table = []
    imbalance = 0.0
    for node in boards.NODES:
        parts = [f.nodes[node] for f in flows]
        joules = {
            ("own power", ""): sum(p.internal_j for p in parts),
            ("heater", ""): sum(p.heater_j for p in parts),
            ("Sun and Earth, less electricity", "radiation"): sum(p.external_j for p in parts),
        }
        for k, link in enumerate(flows[0].links):
            if node in (link.a, link.b):
                other, sign = (link.a, 1.0) if node == link.b else (link.b, -1.0)
                path = (other, link.kind)
                into = sign * sum(f.links[k].heat_j for f in flows)
                joules[path] = joules.get(path, 0.0) + into
        rows += [
            {"case": case, "node": node, "from": source, "by": how, "heat [W]": j / duration}
            for (source, how), j in joules.items()
        ]
        residual = max(abs(p.residual_j) for p in parts)
        imbalance = max(imbalance, residual / flows[0].duration_s)
    return rows, imbalance


def power(heat: dict[str, float]) -> dict[str, Any]:
    left, environment = design_study.power_left(DESIGN)
    orbit = design_study.cold_orbit(environment)
    need = sum(design_study.demand(DESIGN, orbit=orbit).values())
    load, draw = design_study.COLD.load_w, design_study.draw(DESIGN, orbit=orbit)
    return {
        "environment": environment,
        "load_W": load,
        "heater_demand_W": need,
        "losses_W": draw - load - need,
        "left_W": left,
        "output_W": draw + left,
        "installed_W": {h.name: h.power_w for h in DESIGN.heaters},
        "demand_W": {h.name: heat[h.node] for h in DESIGN.heaters},
    }


def comparison() -> dict[str, Any]:
    """Baseline and selected design without heaters, in the two extreme orbits."""
    out: dict[str, Any] = {}
    for design in (design_study.BASELINE, DESIGN):
        T = design_study.extremes(design)
        out[design.name] = {
            "temperatures_degC": {n: list(T[n]) for n in T},
            "heater_demand_W": sum(design_study.demand(design).values()),
            "power_left_W": design_study.power_left(design)[0],
        }
    return out


def source_hash() -> str:
    """One hash over the code behind the numbers, independent of the system's line ends."""
    here = Path(__file__).parent
    files = [*Path(thermal_network.__file__).parent.glob("*.py"), *here.glob("cubesat_*.py")]
    files.remove(here / "cubesat_report.py")  # only writes the pages
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.name):
        digest.update(path.name.encode() + b"\n" + path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def collect(samples: int = SAMPLES, steps: int = 360) -> Evidence:
    """Run everything, about six minutes. steps is the resolution of the assessed orbits."""
    heat = design_study.demand(DESIGN)
    rows, percentiles = sample(samples)
    temperatures, paths, imbalance = curves(steps)
    settings: dict[str, Any] = {
        "design": DESIGN.name,
        "changes": {
            k: [getattr(design_study.BASELINE, k), v]
            for k, v in vars(DESIGN).items()
            if k not in ("name", "heaters") and v != getattr(design_study.BASELINE, k)
        },
        "heaters": [
            {
                "node": h.node,
                "power_W": h.power_w,
                "on_degC": h.on_below_k - ZERO_C,
                "off_degC": h.off_above_k - ZERO_C,
                "read_every_s": h.sample_s,
                "cutoff_opens_degC": h.cutoff.open_above_k - ZERO_C if h.cutoff else None,
            }
            for h in DESIGN.heaters
        ],
        "altitude_m": value("altitude"),
        "inclination_deg": value("inclination"),
        "averaging_of_the_heat_s": HEAT_AVERAGE,
        "averaging_of_the_power_s": cases.ORBIT_AVERAGE,
        "assessed_steps_per_orbit": steps,
        "assessed_orbits_with_heaters": limits.ASSESSED,
        "startup_orbits_with_heaters": limits.STARTUP,
        "tolerance_between_runs": TOLERANCE,
    }
    return Evidence(
        requirements=check_limits(steps),
        temperatures=temperatures,
        heat=paths,
        assumptions=assumptions(heat),
        samples=rows,
        inputs=[
            {"input": k, "value": d.value, "unit": unit(k), "source": d.source}
            for k, d in DATA.items()
        ],
        facts={
            "settings": settings,
            "percentiles_degC": percentiles,
            "power": power(heat),
            "end_to_sun": [
                dict(
                    zip(
                        ("attitude", "missing_W", "battery_h", "environment", "beta_deg"),
                        row,
                        strict=True,
                    )
                )
                for row in design_study.end_to_sun(DESIGN)
            ],
            "comparison": comparison(),
            "numerics": numerics(heat) | {"largest_imbalance_of_a_node_W": imbalance},
            "code": {
                "thermal_network": thermal_network.__version__,
                "source_sha256": source_hash(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
        },
    )


def save(e: Evidence, folder: Path) -> None:
    """Write the evidence. CSV with '\\n' line ends and at most eight significant digits."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        rows: Table = getattr(e, name)
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: f"{x:.8g}" if isinstance(x, float) else x for k, x in row.items()}
                )
    text = json.dumps(e.facts, indent=2, allow_nan=False) + "\n"
    (folder / "facts.json").write_text(text, encoding="utf-8", newline="\n")


def load(folder: Path) -> Evidence:
    """Read what save wrote. Cells that hold a number become floats."""

    def cell(text: str) -> str | float:
        try:
            return float(text)
        except ValueError:
            return text

    tables = {}
    for name in TABLES:
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        tables[name] = [{k: cell(v) for k, v in row.items()} for row in rows]
    facts = json.loads((folder / "facts.json").read_text(encoding="utf-8"))
    return Evidence(**tables, facts=facts)


def compare(old: Evidence, new: Evidence) -> tuple[float, str]:
    """Largest difference of any number in two runs, and its place.

    Raises ValueError if a verdict, a name or the amount of data differs. The code
    versions may differ.
    """
    found: list[tuple[float, str]] = []

    def walk(a: Any, b: Any, where: str) -> None:
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for key in a:
                walk(a[key], b[key], f"{where} {key}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{where} {i + 1}")
        elif type(a) in (int, float) and type(b) in (int, float):
            found.append((abs(a - b), where))
        elif a != b:
            raise ValueError(f"{where}: {a!r} became {b!r}")

    for name in TABLES:
        walk(getattr(old, name), getattr(new, name), name)
    before, after = ({k: v for k, v in e.facts.items() if k != "code"} for e in (old, new))
    walk(before, after, "facts")
    return max(found)
