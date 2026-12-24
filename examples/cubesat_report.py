"""Review report of the selected 3U design as Markdown pages with their evidence (D-050).

    python examples/cubesat_report.py --out DIR      (about seven minutes)
    python examples/cubesat_report.py --check examples/reports/cubesat_3u
    python examples/cubesat_report.py --pages examples/reports/cubesat_3u

--out runs all studies of cubesat_evidence.py and writes their numbers as CSV and
JSON, report.md, assumptions.md and, with matplotlib, temperatures.png. --check runs
them again and compares the numbers with those of an earlier run. --pages only
writes the pages again. They are always made from the files, so no number on them is
typed in.
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import cubesat_boards as boards
import cubesat_cases as cases
import cubesat_design as design_study
import numpy as np
from cubesat_3u import FACES, LONG
from cubesat_3u_data import value
from cubesat_evidence import (
    COLUMNS,
    OUTPUTS,
    TOLERANCE,
    Evidence,
    Row,
    Table,
    collect,
    compare,
    load,
    save,
)
from scipy.stats import binom

HEATED = tuple(design_study.ON_BELOW)
D017 = "d-017-design-environments-nasatm-2001-211221-with-a-30-km-source-sphere--accepted"
NODES = {
    "converter": "power board",
    "obc": "computer",
    "magnetorquer": "magnetorquer board",
    **{face: f"panel {face}" for face in ("+x", "-x", "+y", "-y", "+z", "-z")},
}
INPUTS = {
    "cell_alpha": "Absorptivity of the solar cells",
    "end_alpha": "Absorptivity of the end faces",
    "cell_eps": "Emissivity of the solar cells",
    "end_eps": "Emissivity of the end faces",
    "inner_eps": "Emissivity of the interior",
    "edge_resistance": "Contact resistance of the panel edges (factor)",
    "stack_resistance": "Resistance of the stack and payload mounts (factor)",
    "battery_resistance": "Resistance of the battery mount (factor)",
    "board_conductance": "Conductance between boards [W/K]",
    "battery_view": "Radiating area of the battery (factor)",
    "stack_capacity": "Heat capacity of the electronics (factor)",
    "battery_capacity": "Heat capacity of the battery (factor)",
    "stack_power": "Power of the electronics (factor)",
    "battery_power": "Heat of the battery (factor)",
    "path_efficiency": "Efficiency between cells and loads",
    "standoff_resistance": "Resistance of the standoffs under the payload (factor)",
    "rest_alpha": "Absorptivity of the silver Teflon",
    "rest_eps": "Emissivity of the silver Teflon",
    "foil_eps": "Emissivity of the aluminium foil",
}
CHANGES = {
    "cells": "Share of the long faces covered with cells",
    "rest": "Coating of the rest of the long faces",
    "end_cells": "Share of the end faces covered with cells",
    "end": "Coating of the end faces",
    "payload_foil": "Payload wrapped in aluminium foil",
    "standoff": "Length of the titanium standoffs under the payload [m]",
    "edge_joints": "Contacts of the panel edges (factor)",
    "t_long": "Thickness of the long faces [m]",
    "payload_duty": f"Share of the time that the payload runs, β beyond ±{boards.HIGH_BETA:g}°",
}
VALUES: dict[object, str] = {
    "white": "white paint",
    "teflon2": "silver Teflon, 2 mil",
    "end": "clear anodize",
    "hard": "hard anodize",
    None: "as the stack",
}
NOT_QUANTIFIED = (
    ("One temperature per board", "a part on a board is hotter than its board", "too cool"),
    ("Payload without cables and opening", "both are further heat paths", "too little heat"),
    ("Constant losses between cells and loads", "they follow the current", "either way"),
    ("Efficiency of the cells is 30 %", "ageing, temperature, low Sun", "too much power"),
    ("Exact pointing", "tumbling, other attitudes after a fault", "either way"),
    ("Material values do not vary with temperature", "k(T), c(T), emittance(T)", "either way"),
    ("Constant heat of the battery", "charge and discharge over the orbit", "either way"),
)


def number(x: object, digits: int = 1, sign: bool = False) -> str:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return "" if x is None else str(x)
    text = f"{x:{'+' if sign else ''}.{digits}f}"
    text = text.lstrip("+-") if float(text) == 0.0 else text
    return text.replace("-", "−")


def markdown(header: list[str], rows: list[list[str]]) -> str:
    """A table. Columns that hold numbers are aligned to the right."""
    value_or_pair = re.compile(r"[+−]?[0-9][0-9.+−/ ]*( [KW])?")
    numeric = [any(value_or_pair.fullmatch(row[i]) for row in rows) for i in range(len(header))]
    lines = [header, ["---:" if right else "---" for right in numeric], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def label(node: object) -> str:
    return NODES.get(str(node), str(node))


def digits_and_unit(column: str) -> tuple[int, str]:
    return (2, "W") if column == "power draw" else (1, "K")


def ends(row: Row, column: str) -> list[float]:
    """Changes at the low and the high end of a range. Empty if there is none."""
    return [x for end in ("low", "high") if isinstance(x := row[f"{column}, {end}"], float)]


def both(row: Row, column: str) -> str:
    digits, _ = digits_and_unit(column)
    return " / ".join(number(x, digits, True) for x in ends(row, column)) or "–"


def kind(e: Evidence, name: str) -> Table:
    return [r for r in e.assumptions if r["kind"] == name]


def described(row: Row) -> str:
    return f"{INPUTS[row['assumption']]}, {row['alternative']}"


def largest(e: Evidence, column: str, count: int = 3) -> str:
    """The inputs that move one result most, with both changes."""
    _, unit = digits_and_unit(column)
    rows = sorted(kind(e, "input"), key=lambda r: -max(map(abs, ends(r, column))))
    names = [re.sub(r" [(\[].*", "", INPUTS[r["assumption"]]) for r in rows[:count]]
    changes = [f"{both(r, column)} {unit}" for r in rows[:count]]
    return "; ".join(f"{a}: {b}" for a, b in zip(names, changes, strict=True))


def spread(e: Evidence, column: str) -> float:
    """Root sum of squares of the larger change of every input range."""
    return float(np.sqrt(sum(max(map(abs, ends(r, column))) ** 2 for r in kind(e, "input"))))


def choice(x: object) -> str:
    """Value of one design choice in words."""
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:g}" if isinstance(x, (int, float)) else VALUES.get(x, str(x))


def covered(name: str, share: float) -> str | None:
    """Share of a face with solar cells, and their number. None for other choices."""
    face = {"cells": "+y", "side_cells": "+y", "end_cells": "+x"}.get(name)
    if face is None:
        return None
    count = share / boards.share(1, face)
    whole = f", {count:.0f} cells" if abs(count - round(count)) < 1e-6 and count > 0.5 else ""
    return f"{100 * share:.0f} %{whole}"


def reached(operating: Table) -> str:
    rows = []
    for part, nodes in cases.PARTS.items():
        row = [label(part)]
        for side, extreme in (("MAX", max), ("MIN", min)):
            found = extreme(
                (r for r in operating if r["node"] in nodes and side in r["requirement"]),
                key=lambda r: float(r["reached [degC]"]),
            )
            minutes = number(found["reached after noon [min]"], 0)
            row += [number(found["reached [degC]"]), minutes, found["set by"]]
        rows.append(row)
    where = ["At [min]", "Set by"]
    return markdown(["Part", "Hottest", *where, "Coldest", *where], rows)


def orbits(rows: Table) -> str:
    """The orbits that set a value, with the environment of every averaging time."""
    out: dict[str, dict[str, set[str]]] = {}
    for r in rows:
        if r["set by"]:
            found = out.setdefault(r["set by"], {"names": set(), "times": set(), "beta": set()})
            found["names"].add(f"`{r['environment']}`")
            found["times"].add(f"{r['averaged over [s]']:g}")
            found["beta"].add(number(r["beta [deg]"]))
    return markdown(
        ["Orbit", "Environment", "Averaged over [s]", "β [°]"],
        [
            [
                name,
                ", ".join(sorted(x["names"])),
                ", ".join(sorted(x["times"], key=float)),
                ", ".join(sorted(x["beta"])),
            ]
            for name, x in out.items()
        ],
    )


def rank_interval(values: list[float], quantile: float, confidence: float = 0.95) -> list[float]:
    """Interval of a quantile from the ranks of independent draws, for any distribution."""
    x, tail = sorted(values), (1.0 - confidence) / 2.0
    low = int(binom.ppf(tail, len(x), quantile))
    high = int(binom.ppf(1.0 - tail, len(x), quantile)) + 1
    return [x[max(low, 1) - 1], x[min(high, len(x)) - 1]]


def uncertainty(e: Evidence) -> str:
    rows = []
    for column in COLUMNS:
        digits, unit = digits_and_unit(column)
        p = e.facts["percentiles_degC"].get(column)
        percentiles = " / ".join(number(p[q]) for q in ("p05", "p50", "p95")) if p else "–"
        combined = f"{number(spread(e, column), digits)} {unit}"
        interval = "–"
        if p:
            draws = [r[f"{column} [degC]"] for r in e.samples]
            interval = " to ".join(number(x) for x in rank_interval(draws, 0.95))
        rows.append([column, combined, percentiles, interval, largest(e, column)])
    percent = ["P05 / P50 / P95 [°C]", "P95 lies in [°C]"]
    return markdown(["Result", "Combined", *percent, "Largest inputs, low / high end"], rows)


def heat_table(e: Evidence) -> str:
    """Average heat into the units with a heater, by kind of path."""
    kinds = ["own power", "heater", "mounts to panels", "radiation, panels", "other units"]

    def column(row: Row) -> str:
        if row["from"] in FACES:
            return "mounts to panels" if row["by"] == "conduction" else "radiation, panels"
        return row["from"] if row["from"] in kinds else "other units"

    sums: dict[str, dict[str, float]] = {}
    for r in e.heat:
        if r["node"] in HEATED:
            unit = sums.setdefault(f"{r['node']}, {r['case']}", dict.fromkeys(kinds, 0.0))
            unit[column(r)] += r["heat [W]"]
    rows = [[name, *(number(x, 2, True) for x in unit.values())] for name, unit in sums.items()]
    return markdown(["Unit and case", *kinds], rows)


def designs(e: Evidence) -> str:
    rows = []
    for name, d in e.facts["comparison"].items():
        T = d["temperatures_degC"]
        pairs = [f"{number(T[n][0])} / {number(T[n][1])}" for n in HEATED]
        coldest = number(min(T[n][1] for n in LONG))
        demand, left = number(d["heater_demand_W"], 2), number(d["power_left_W"], 2, True)
        rows.append([name, *pairs, coldest, demand, left])
    header = ["Design", *HEATED, "long faces, coldest", "heat [W]", "power left [W]"]
    return markdown(header, rows)


def verdicts(rows: Table) -> str:
    out = []
    for r in rows:
        upper = "MAX" in r["requirement"]
        margin, allowance = r["margin [K]"], r["allowance [K]"]
        held = not upper and r["node"] in HEATED
        out.append(
            [
                f"{label(r['node'])} {'≤' if upper else '≥'} {number(r['limit [degC]'], 0)}",
                number(r["reached [degC]"]),
                number(margin, sign=True),
                "heater" if held else number(allowance),
                "" if held else number(margin - allowance, sign=True),
                number(r["numerical error [K]"], 2),
                r["verdict"],
                r["set by"],
            ]
        )
    return markdown(
        ["Limit", "Reached", "Margin", "Allowance", "Left", "Numerical", "Verdict", "Set by"], out
    )


def outside(e: Evidence, operating: Table) -> float:
    """How far [K] the stored curves go beyond the values reached in the requirements."""
    out = 0.0
    for r in operating:
        curve = [row[f"{r['node']} [degC]"] for row in e.temperatures]
        reached = r["reached [degC]"]
        beyond = max(curve) - reached if "MAX" in r["requirement"] else reached - min(curve)
        out = max(out, beyond)
    return out


def not_passed(operating: Table) -> str:
    """Operating limits with another verdict than "pass"."""
    out = [
        f"{'Hottest' if r['requirement'].startswith('MAX') else 'Coldest'} {r['node']}:\n   "
        f"{r['verdict']}, margin {number(r['margin [K]'])} K, "
        f"allowance {number(r['allowance [K]'])} K."
        for r in operating
        if r["verdict"] != "pass"
    ]
    if out:
        return " ".join(out)
    left = {
        f"{'hot' if 'MAX' in r['requirement'] else 'cold'} {label(r['node'])}": r["margin [K]"]
        - r["allowance [K]"]
        for r in operating
        if r["allowance [K]"]
    }
    least = sorted(left, key=lambda name: left[name])[:2]
    close = " and ".join(f"the {name} with {number(left[name])} K" for name in least)
    return f"All of them hold with their allowance. The least is\n   left at {close}."


def beyond_the_allowance(e: Evidence) -> str:
    """Choices of the model that would use up what is left of a hot margin."""
    out = []
    for node in ("battery", "transceiver"):
        limit = next(r for r in e.requirements if r["requirement"] == f"MAX {node}")
        left = limit["margin [K]"] - limit["allowance [K]"]
        for r in kind(e, "model"):
            shift = max(ends(r, f"{node} hottest"), default=0.0)
            if shift > left > 0:
                out.append(
                    f"{r['assumption']}.\n   With the alternative ({r['alternative']}) the "
                    f"{node} gets\n   {number(shift)} K hotter, but only {number(left)} K are "
                    "left after the allowance."
                )
    return " ".join(out) or "None of them uses up a hot margin that is left."


def report_page(e: Evidence, figure: bool) -> str:
    f = e.facts
    operating = [r for r in e.requirements if not r["requirement"].startswith("SURVIVAL")]
    survival = [r for r in e.requirements if r["requirement"].startswith("SURVIVAL")]
    known = [r for r in survival if r["limit [degC]"] != ""]
    unknown = [r for r in survival if r["limit [degC]"] == ""]
    passed, survives = (sum(r["verdict"] == "pass" for r in rows) for rows in (operating, known))
    missing = sorted({x for r in known for x in re.findall("no result for '(.*?)'", r["reason"])})

    p, n, code = f["power"], f["numerics"], f["code"]
    left, output = p["left_W"], p["output_W"]
    taken = output - left
    more = spread(e, "power draw")
    enough = (
        f"Then {number(left - more, 2)} W are left, so the lower limits of units with a heater\n"
        "   hold over the ranges too."
        if left > more
        else f"That is {number(more - left, 2)} W too much, so the lower limits of units with a\n"
        "   heater hold with nominal inputs only."
    )
    short = max(x["missing_W"] for x in f["end_to_sun"])
    hours = min(x["battery_h"] for x in f["end_to_sun"])
    others = f" Orbits without enough power: {'; '.join(missing)}." if missing else ""
    step = number(n["half_the_time_step_K"], 2)
    startup = f["settings"]["startup_orbits_with_heaters"]
    assessed = f["settings"]["assessed_orbits_with_heaters"]
    changes = [
        [CHANGES[k], *(covered(k, x) or choice(x) for x in pair)]
        for k, pair in f["settings"]["changes"].items()
    ]
    heaters = [
        [h["node"], f"{h['power_W']:g}", number(h["on_degC"], 0), number(h["off_degC"], 0)]
        for h in f["settings"]["heaters"]
    ]
    picture = """
![Battery, payload and transceiver over one orbit](temperatures.png)

One orbit of the hottest transmitting and of the coldest operating case. Grey is the
eclipse, the dashed lines are the limits. The kinks on the right are thermostats that
switch.
"""
    return f"""# Thermal review of the 3U example

An illustrative spacecraft, not a real one. Component data are published values.
Geometry, mounts and coatings are choices of this example. Nothing here has been
compared with hardware. `examples/cubesat_report.py` writes this page from the files
next to it.

**Result.** {passed} of {len(operating)} operating limits pass. {survives} of {len(known)} survival
limits are shown to hold, and {len(unknown)} nodes have no published survival limit.

**Open points.**

1. *Operating limits.* {not_passed(operating)}
2. *Power.* In the environment that leaves the least power (`{p["environment"]}`) the
   cells deliver {number(output, 2)} W over an orbit. Loads, heaters and the losses on the way
   to them take {number(taken, 2)} W, so {number(left, 2)} W are left. Over the input ranges the
   draw can grow by {number(more, 2)} W. {enough}
3. *An end at the Sun.* In survival mode the cells then deliver up to {number(short, 1)} W too
   little for the heaters. A full battery bridges about {number(hours, 0)} hours. The attitude
   must not last longer. A slender body does not keep spinning about its long axis, but
   nothing here shows how fast it leaves it
   ([D-053](../../../DECISIONS.md#d-053-power-and-survival-of-the-3u-example)).{others}
4. *Choices of the model.* {beyond_the_allowance(e)}
   The [assumptions page](assumptions.md) gives the size of every assumption and lists
   those without a number.

## 1. What temperatures will the equipment reach?

Hottest and coldest values in °C while operating, with heaters, and the minutes after
orbit noon at which they occur:

{reached(operating)}

{orbits(operating)}

Every case starts from the steady state for the average loads of its orbit. The first
{startup} orbits settle and are left out, the next {assessed} are assessed.

Every part is judged in the environment that is averaged over its own time constant
([D-017](../../../DECISIONS.md#{D017})).
The curves use the environments of the transceiver (hot) and the battery (cold). There
the other parts go up to {number(outside(e, operating))} K beyond the table.
{picture if figure else ""}
## 2. How uncertain is the prediction?

{len(kind(e, "input"))} inputs vary over ranges, most of them published, independent of each other.
*Combined* is the root sum of squares of the changes at the ends of the ranges. The
percentiles come from {f["percentiles_degC"]["samples"]} random draws. P95 itself lies in the
interval given with 95 % confidence, which shows whether the draws are enough.

{uncertainty(e)}

## 3. What should change?

Hottest / coldest values in °C without heaters, with twice the time step of the other
sections. *Heat* keeps {", ".join(HEATED)} at their switch-on
temperatures in the coldest half hour. *Power left* is what the cells deliver over a
whole orbit minus loads, heaters and losses.

{designs(e)}

{markdown(["Change", "Baseline", "Selected"], changes)}

{markdown(["Heater on", "Power [W]", "On below [°C]", "Off above [°C]"], heaters)}

Average heat into the units with a heater, in W. Negative values leave the unit:

{heat_table(e)}

[heat.csv](heat.csv) has every path of every node. The steps in between are in
[D-053](../../../DECISIONS.md#d-053-power-and-survival-of-the-3u-example), the reasons of
the other changes in [D-047](../../../DECISIONS.md#d-047-design-study-of-the-3u-example).
The input to measure first is the one that moves the power draw most:
{largest(e, "power draw", 1)}.

## 4. Are the requirements met?

Limits and temperatures in °C, the other numbers in K. *Allowance* is the combined
effect of the input ranges and *left* the margin after it. A limit that a heater holds
has no allowance in kelvin, its uncertainty is the power draw of section 2.
*Numerical* is the error estimated from a run with half the time step.

{verdicts(operating)}

Survival, in every attitude that may last. The battery is charged on every orbit, so its
charging limits hold here too:

{verdicts(known)}

No published survival limit: {", ".join(label(r["node"]) for r in unknown)}.

## 5. Can the result be defended?

| Question | Evidence |
| --- | --- |
| Inputs | [inputs.csv](inputs.csv), every value with unit and source, or marked illustrative |
| Settings | [facts.json](facts.json): orbit, design, heaters, steps, seeds, versions |
| Temperatures | [temperatures.csv](temperatures.csv), all nodes over the two orbits above |
| Verdicts | [requirements.csv](requirements.csv), with the source of each limit |
| Uncertainty | [assumptions.csv](assumptions.csv) and [samples.csv](samples.csv) |
| Time step | half of it changes the results of section 2 by up to {step} K |
| View factors | another ray seed changes them by up to {n["other_ray_seed_K"]:.1g} K |
| Heat balance | closes at every node within {n["largest_imbalance_of_a_node_W"]:.0e} W |
| Method | closed-form and published cases in [VALIDATION.md](../../../VALIDATION.md) |
| Hardware | none |

Made with thermal-network {code["thermal_network"]}, source hash `{code["source_sha256"][:12]}`.
This command runs everything again and compares the numbers:

```bash
python examples/cubesat_report.py --check examples/reports/cubesat_3u
```
"""


def assumptions_page(e: Evidence, least_k: float = 0.5, least_w: float = 0.1) -> str:
    def shows(row: Row) -> bool:
        return max(map(abs, ends(row, "power draw"))) >= least_w or any(
            abs(x) >= least_k for column in OUTPUTS for x in ends(row, column)
        )

    inputs = sorted(
        kind(e, "input"), key=lambda r: -max(abs(x) for c in OUTPUTS for x in ends(r, c))
    )
    shown = [r for r in inputs if shows(r)]
    header = [f"{c} [{digits_and_unit(c)[1]}]" for c in COLUMNS]
    model = [
        [r["assumption"], r["alternative"], *(both(r, c) for c in COLUMNS)]
        for r in kind(e, "model")
    ]
    ranges = [[described(r), *(both(r, c) for c in COLUMNS)] for r in shown]
    return f"""# Assumptions of the 3U review

What each assumption is worth for the selected design. The numbers are changes against
the [report](report.md): positive means hotter, or more power needed, than reported. The
heaters keep their nominal power in the three temperature columns.

## Choices of the model

{markdown(["Assumption", "Alternative", *header], model)}

A dash means not computed.

## Inputs with a range

Changes at the low / high end:

{markdown(["Input and range", *header], ranges)}

The other {len(inputs) - len(shown)} inputs change these temperatures by less than {least_k:g} K
and the power draw by less than {least_w:g} W. [assumptions.csv](assumptions.csv) has all of
them with the sources of the ranges and alternatives.

## Without a number

*Error* is the direction in which the report is wrong if the assumption fails.

{markdown(["Assumption", "What is left out", "Error"], [list(row) for row in NOT_QUANTIFIED])}
"""


def draw(e: Evidence, path: Path) -> None:
    """Battery, payload and transceiver over the two orbits, against their limits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(9.0, 7.2), sharex="col", sharey="row")
    for j, mode in enumerate(dict.fromkeys(r["case"] for r in e.temperatures)):
        rows = [r for r in e.temperatures if r["case"] == mode]
        t = np.array([r["time [s]"] for r in rows]) / 60.0
        dark = np.array([bool(r["eclipse"]) for r in rows])
        for i, node in enumerate(HEATED):
            ax = axes[i, j]
            ax.plot(t, [r[f"{node} [degC]"] for r in rows], color="#1f5fa8", lw=1.8)
            if dark.any():
                ax.axvspan(t[dark][0], t[dark][-1], color="0.90", lw=0)
            for name in (f"limit_{node}", f"limit_{node}_max"):
                ax.axhline(value(name), color="#a33", lw=1.2, ls="--")
            ax.margins(x=0)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{node.capitalize()} [°C]")
        sun = "" if dark.any() else ", no eclipse"
        axes[0, j].set_title(f"{mode.capitalize()}{sun}", fontsize=12, loc="left")
        axes[-1, j].set_xlabel("Time since orbit noon [min]")
    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_pages(folder: Path) -> None:
    """Make the pages from the files in the folder."""
    e = load(folder)
    picture = folder / "temperatures.png"
    try:
        draw(e, picture)
    except ModuleNotFoundError as err:
        if err.name != "matplotlib":
            raise
        print("No new figure: matplotlib is missing (pip install 'thermal-network[plot]').")
    pages = {"report.md": report_page(e, picture.exists()), "assumptions.md": assumptions_page(e)}
    for name, page in pages.items():
        (folder / name).write_text(page, encoding="utf-8", newline="\n")
    print(f"Report: {folder / 'report.md'}")


def check(folder: Path) -> None:
    """Run everything again. Ends with an error if the result is another one."""
    with tempfile.TemporaryDirectory() as new:
        save(collect(), Path(new))
        before, after = load(folder), load(Path(new))
    if before.facts["code"]["source_sha256"] != after.facts["code"]["source_sha256"]:
        print("The code has changed since the report was made.")
    difference, where = compare(before, after)
    print(f"Same verdicts. Largest difference {difference:.1e} at {where}.")
    if difference > TOLERANCE:
        raise SystemExit(f"not reproduced within {TOLERANCE:g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path, help="run everything and write into this folder")
    what.add_argument("--check", type=Path, help="run everything and compare with this folder")
    what.add_argument("--pages", type=Path, help="write the pages of this folder again")
    args = parser.parse_args()
    if args.check:
        check(args.check)
    elif args.out:
        save(collect(), args.out)
        write_pages(args.out)
    else:
        write_pages(args.pages)


if __name__ == "__main__":
    main()
